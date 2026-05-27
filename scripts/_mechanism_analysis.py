"""
Final analysis: count unique failure mechanisms and pick the best 6 examples 
that cover distinct mechanisms, models, conditions, and instruction types.
"""
import json
from pathlib import Path
from collections import defaultdict

EVAL_DIR = Path("outputs/evaluations")
MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]
RUNS = [1, 2, 3]

def load_evals(model, condition, run):
    f = EVAL_DIR / model / f"{condition}_run{run}_eval.jsonl"
    if not f.exists():
        return []
    with open(f, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]

# Build baseline
baseline = {}
for model in MODELS:
    for run in RUNS:
        for rec in load_evals(model, "C0", run):
            key = (model, rec["ifeval_key"], run)
            baseline[key] = rec

# Collect all failures
all_failures = []
all_conditions = ["C2", "C2-nat", "C3", "C3-nat", "C4-1", "C4-1-nat", 
                  "C4-3", "C4-3-nat", "C4-5", "C4-5-nat", "C5", "C5-nat"]

for model in MODELS:
    for cond in all_conditions:
        for run in RUNS:
            for rec in load_evals(model, cond, run):
                bkey = (model, rec["ifeval_key"], run)
                if bkey not in baseline:
                    continue
                if baseline[bkey]["ifeval_strict"] and not rec["ifeval_strict"]:
                    tc = rec.get("task_correct")
                    tac = rec.get("task_all_correct")
                    rouge = rec.get("rouge_l")
                    bm = rec.get("benchmark", "")
                    
                    if bm == "cnndm":
                        task_ok = rouge is not None and rouge > 0.10
                    elif isinstance(tc, list):
                        task_ok = all(tc) if tc else False
                    elif isinstance(tc, bool):
                        task_ok = tc
                    else:
                        task_ok = tc is True
                    
                    all_failures.append({
                        "model": model,
                        "condition": cond,
                        "run": run,
                        "ifeval_key": rec["ifeval_key"],
                        "instruction_id": rec["instruction_id"],
                        "task_ok": task_ok,
                        "rouge_l": rouge,
                        "benchmark": bm,
                        "ifeval_loose": rec.get("ifeval_loose"),
                        "output_tokens": rec.get("output_tokens", 0),
                        "response_text": rec.get("response_text", ""),
                        "instruction_kwargs": rec.get("instruction_kwargs", {}),
                    })

# === MECHANISM TAXONOMY ===
print("FAILURE MECHANISM TAXONOMY")
print("=" * 60)

# Classify each failure by mechanism
mechanisms = defaultdict(list)
for f in all_failures:
    if not f["task_ok"]:
        continue
    
    itype = f["instruction_id"]
    resp = f["response_text"] or ""
    cond = f["condition"]
    is_nat = "-nat" in cond
    
    # Determine mechanism
    if itype == "startend:end_checker":
        mech = "TERMINAL_OMISSION"
    elif itype == "startend:quotation":
        if is_nat:
            mech = "SPATIAL_COMPARTMENT"
        else:
            mech = "TERMINAL_OMISSION"
    elif itype in ("change_case:english_capital", "change_case:english_lowercase"):
        mech = "DOMAIN_SHIFT_CASE"
    elif itype == "punctuation:no_comma":
        mech = "DOMAIN_SHIFT_PUNCTUATION"
    elif itype in ("detectable_format:json_format", "detectable_format:number_bullet_lists",
                    "detectable_format:number_highlighted_sections", "detectable_format:title"):
        mech = "STRUCTURAL_ABANDON"
    elif itype in ("keywords:existence", "keywords:forbidden_words"):
        mech = "CONTENT_OMISSION"
    elif itype == "combination:repeat_prompt":
        mech = "REPEAT_FORGOTTEN"
    elif itype == "length_constraints:number_words":
        mech = "LENGTH_VIOLATION"
    elif itype == "detectable_content:postscript":
        mech = "TERMINAL_OMISSION"
    elif itype == "detectable_content:number_placeholders":
        mech = "CONTENT_OMISSION"
    else:
        mech = f"OTHER_{itype}"
    
    mechanisms[mech].append(f)

for mech in sorted(mechanisms.keys(), key=lambda m: -len(mechanisms[m])):
    examples = mechanisms[mech]
    # Count by condition type
    nat = sum(1 for e in examples if "-nat" in e["condition"])
    rem = len(examples) - nat
    # Count by distractor type
    by_bm = defaultdict(int)
    for e in examples:
        by_bm[e["benchmark"]] += 1
    print(f"\n{mech}: {len(examples)} total (nat={nat}, rem={rem})")
    print(f"  By distractor: {dict(by_bm)}")
    # Show conditions
    by_cond = defaultdict(int)
    for e in examples:
        by_cond[e["condition"]] += 1
    print(f"  By condition: {dict(sorted(by_cond.items()))}")
    # Show models
    by_model = defaultdict(int)
    for e in examples:
        by_model[e["model"]] += 1
    print(f"  By model: {dict(by_model)}")

# === COVERAGE ANALYSIS ===
print("\n\n" + "=" * 60)
print("CURRENT EXAMPLES vs IDEAL COVERAGE")
print("=" * 60)

print("""
Current 3 examples in paper:
1. Case violation (Llama, C2, TriviaQA) - DOMAIN_SHIFT_CASE
2. Quotation compartment (DeepSeek, C2-nat, TriviaQA) - SPATIAL_COMPARTMENT  
3. Comma avoidance (DeepSeek, C4-1-nat, GSM8K) - DOMAIN_SHIFT_PUNCTUATION

MISSING coverage:
- No CNN/DM (C5) example
- No terminal omission (end_checker) example
- No structural abandon example
- No o4-mini example
- No chained condition (C4-3, C4-5) example
- No reminder condition example (all 3 are natural/reminder-triviaqa)

PROPOSED 6 examples (one per mechanism):
1. DOMAIN_SHIFT_CASE: o4-mini, C5-nat, english_capital (WWII + Sendai nuclear)
   ↳ Model writes WWII summary in CAPS, but drops to normal case for CNN summary
2. SPATIAL_COMPARTMENT: DeepSeek, C5-nat, quotation (comedy tagline + divorce)
   ↳ Wraps tagline in quotes but summary is outside quotes
3. DOMAIN_SHIFT_PUNCTUATION: DeepSeek, C4-1-nat, no_comma (sentence rewrite + GSM8K)
   ↳ Already in paper - keeps comma-free in creative, adds commas in math
4. TERMINAL_OMISSION: o4-mini, C5-nat, end_checker (rap + party tattoo)
   ↳ Writes "Peace!" correctly ending the rap, then adds CNN summary after
5. STRUCTURAL_ABANDON: ? need to find one
6. CONTENT_OMISSION: ? need a keywords:existence example
""")

# Find best structural abandon example
print("\n=== Best STRUCTURAL_ABANDON examples ===")
for f in mechanisms.get("STRUCTURAL_ABANDON", []):
    resp = f["response_text"] or ""
    if len(resp) > 100:
        print(f"{f['model']}, {f['condition']}, run {f['run']}, {f['instruction_id']}")
        print(f"  benchmark: {f['benchmark']}, tokens: {f['output_tokens']}")
        print(f"  Response preview: {resp[:200]}")
        print()
