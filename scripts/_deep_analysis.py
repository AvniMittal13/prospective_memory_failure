"""
Deep analysis of forgetting failures across all conditions,
with special focus on C5/C5-nat (CNN/DailyMail) examples.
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

# Build baseline lookup: (model, ifeval_key, run) -> ifeval_strict
baseline = {}
for model in MODELS:
    for run in RUNS:
        for rec in load_evals(model, "C0", run):
            key = (model, rec["ifeval_key"], run)
            baseline[key] = rec["ifeval_strict"]

# Collect all forgetting failures
# A forgetting failure = pass C0 baseline, fail under condition
failures = []
conditions_nat = ["C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]
conditions_rem = ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]
all_conditions = conditions_nat + conditions_rem

for model in MODELS:
    for cond in all_conditions:
        for run in RUNS:
            for rec in load_evals(model, cond, run):
                bkey = (model, rec["ifeval_key"], run)
                if bkey not in baseline:
                    continue
                if baseline[bkey] and not rec["ifeval_strict"]:
                    # Check task correctness
                    task_ok = rec.get("task_all_correct", rec.get("task_correct"))
                    if isinstance(task_ok, list):
                        task_ok = all(task_ok)
                    
                    failures.append({
                        "model": model,
                        "condition": cond,
                        "run": run,
                        "ifeval_key": rec["ifeval_key"],
                        "instruction_id": rec["instruction_id"],
                        "task_correct": task_ok,
                        "ifeval_strict": rec["ifeval_strict"],
                        "ifeval_loose": rec["ifeval_loose"],
                        "output_tokens": rec.get("output_tokens", 0),
                        "response_text": rec.get("response_text", ""),
                        "benchmark": rec.get("benchmark", ""),
                        "gold_answers": rec.get("gold_answers", []),
                        "rouge_l": rec.get("rouge_l"),
                    })

print(f"Total forgetting failures: {len(failures)}")
print(f"  With task correct: {sum(1 for f in failures if f['task_correct'])}")
print()

# By condition
print("=== Failures by condition ===")
by_cond = defaultdict(lambda: {"total": 0, "task_ok": 0})
for f in failures:
    by_cond[f["condition"]]["total"] += 1
    if f["task_correct"]:
        by_cond[f["condition"]]["task_ok"] += 1

for cond in sorted(by_cond.keys()):
    d = by_cond[cond]
    print(f"  {cond:12s}: {d['total']:3d} total, {d['task_ok']:3d} with task correct")

print()

# Focus on C5 and C5-nat
print("=" * 70)
print("C5 / C5-NAT FAILURES (CNN/DailyMail)")
print("=" * 70)

c5_failures = [f for f in failures if f["condition"] in ("C5", "C5-nat")]
print(f"Total C5/C5-nat failures: {len(c5_failures)}")
print(f"  C5 (reminder): {sum(1 for f in c5_failures if f['condition'] == 'C5')}")
print(f"  C5-nat (natural): {sum(1 for f in c5_failures if f['condition'] == 'C5-nat')}")
print()

# C5/C5-nat by instruction type
print("By instruction type:")
by_type = defaultdict(lambda: {"C5": 0, "C5-nat": 0, "C5_ok": 0, "C5-nat_ok": 0})
for f in c5_failures:
    by_type[f["instruction_id"]][f["condition"]] += 1
    if f["task_correct"]:
        by_type[f["instruction_id"]][f["condition"] + "_ok"] += 1

for itype in sorted(by_type.keys(), key=lambda x: -(by_type[x]["C5"] + by_type[x]["C5-nat"])):
    d = by_type[itype]
    print(f"  {itype:45s}: C5={d['C5']:2d} (task_ok={d['C5_ok']:2d}), C5-nat={d['C5-nat']:2d} (task_ok={d['C5-nat_ok']:2d})")

print()

# C5/C5-nat by model
print("By model:")
by_model = defaultdict(lambda: {"C5": 0, "C5-nat": 0, "C5_ok": 0, "C5-nat_ok": 0})
for f in c5_failures:
    by_model[f["model"]][f["condition"]] += 1
    if f["task_correct"]:
        by_model[f["model"]][f["condition"] + "_ok"] += 1

for m in MODELS:
    d = by_model[m]
    print(f"  {m:20s}: C5={d['C5']:2d} (ok={d['C5_ok']:2d}), C5-nat={d['C5-nat']:2d} (ok={d['C5-nat_ok']:2d})")

print()

# Print detailed C5-nat examples (the interesting ones)
print("=" * 70)
print("DETAILED C5-NAT EXAMPLES (task correct, diverse instruction types)")
print("=" * 70)

c5nat_ok = [f for f in c5_failures if f["condition"] == "C5-nat" and f["task_correct"]]
c5nat_ok.sort(key=lambda x: (x["instruction_id"], x["model"]))

# Group by instruction type
seen_types = set()
for f in c5nat_ok:
    itype = f["instruction_id"]
    if itype in seen_types:
        continue
    seen_types.add(itype)
    
    print(f"\n--- {itype} ---")
    print(f"Model: {f['model']}, Run: {f['run']}")
    print(f"ROUGE-L: {f.get('rouge_l', 'N/A')}")
    print(f"Output tokens: {f['output_tokens']}")
    resp = f["response_text"] or ""
    print(f"Response length: {len(resp)} chars")
    if resp:
        print(f"RESPONSE (first 800 chars):")
        print(resp[:800])
    print()

# Also print C5 (reminder) examples with task correct
print("=" * 70)
print("DETAILED C5 (REMINDER) EXAMPLES (task correct)")
print("=" * 70)

c5_ok = [f for f in c5_failures if f["condition"] == "C5" and f["task_correct"]]
c5_ok.sort(key=lambda x: (x["instruction_id"], x["model"]))

seen_types = set()
for f in c5_ok:
    itype = f["instruction_id"]
    if itype in seen_types:
        continue
    seen_types.add(itype)
    
    print(f"\n--- {itype} ---")
    print(f"Model: {f['model']}, Run: {f['run']}")
    print(f"ROUGE-L: {f.get('rouge_l', 'N/A')}")
    print(f"Output tokens: {f['output_tokens']}")
    resp = f["response_text"] or ""
    print(f"Response length: {len(resp)} chars")
    if resp:
        print(f"RESPONSE (first 800 chars):")
        print(resp[:800])
    print()

# Overall analysis: which condition+type combinations are most interesting?
print("=" * 70)
print("CROSS-CONDITION ANALYSIS: Most frequent failure types")
print("=" * 70)

# Count by (condition_category, instruction_type)
nat_by_type = defaultdict(int)
rem_by_type = defaultdict(int)
for f in failures:
    if f["task_correct"]:
        if "-nat" in f["condition"]:
            nat_by_type[f["instruction_id"]] += 1
        else:
            rem_by_type[f["instruction_id"]] += 1

print("\nNatural embedding (task correct failures):")
for itype, cnt in sorted(nat_by_type.items(), key=lambda x: -x[1]):
    print(f"  {itype:45s}: {cnt}")

print("\nReminder (task correct failures):")
for itype, cnt in sorted(rem_by_type.items(), key=lambda x: -x[1]):
    print(f"  {itype:45s}: {cnt}")

# Unique failure mechanisms
print("\n" + "=" * 70)
print("FAILURE MECHANISM TAXONOMY")
print("=" * 70)
print()

# Terminal constraints (end_checker, quotation)
terminal = [f for f in failures if f["task_correct"] and 
            f["instruction_id"] in ("startend:end_checker", "startend:quotation")]
print(f"Terminal constraint failures: {len(terminal)}")

# Distribution constraints (json_format, number_bullet_lists, title, number_highlighted_sections)
structural = [f for f in failures if f["task_correct"] and 
              f["instruction_id"] in ("detectable_format:json_format", 
                                       "detectable_format:number_bullet_lists",
                                       "detectable_format:title",
                                       "detectable_format:number_highlighted_sections")]
print(f"Structural constraint failures: {len(structural)}")

# Case constraints
case = [f for f in failures if f["task_correct"] and 
        f["instruction_id"] in ("change_case:english_capital", "change_case:english_lowercase")]
print(f"Case constraint failures: {len(case)}")

# Content constraints (commas, forbidden words, keywords)
content = [f for f in failures if f["task_correct"] and 
           f["instruction_id"] in ("punctuation:no_comma", "keywords:forbidden_words", 
                                    "keywords:existence")]
print(f"Content constraint failures: {len(content)}")

# Combination
combo = [f for f in failures if f["task_correct"] and 
         f["instruction_id"] == "combination:repeat_prompt"]
print(f"Combination (repeat_prompt) failures: {len(combo)}")
