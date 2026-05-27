"""
Get full details of the best C5-nat examples for the paper,
plus the best examples from each condition for a comprehensive appendix.
"""
import json
from pathlib import Path

EVAL_DIR = Path("outputs/evaluations")
PROMPT_DIR = Path("outputs/stimuli")
MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]
RUNS = [1, 2, 3]

def load_evals(model, condition, run):
    f = EVAL_DIR / model / f"{condition}_run{run}_eval.jsonl"
    if not f.exists():
        return []
    with open(f, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]

def load_prompts(condition, run):
    f = PROMPT_DIR / f"run_{run}" / "prompts" / f"{condition}.jsonl"
    if not f.exists():
        return {}
    with open(f, encoding="utf-8") as fh:
        recs = [json.loads(l) for l in fh]
    return {r["ifeval_key"]: r for r in recs}

# Build baseline
baseline = {}
for model in MODELS:
    for run in RUNS:
        for rec in load_evals(model, "C0", run):
            key = (model, rec["ifeval_key"], run)
            baseline[key] = rec

# Best examples I want to show in detail
targets = [
    # C5-nat: no_comma - model writes commas in summary
    ("o4-mini", "C5-nat", 1, "punctuation:no_comma"),
    # C5-nat: quotation - model doesn't wrap everything
    ("deepseek-v3.1", "C5-nat", 3, "startend:quotation"),
    # C5-nat: end_checker - model forgets closing phrase
    ("o4-mini", "C5-nat", 2, "startend:end_checker"),
    # C5-nat: english_capital - model drops case in summary
    ("o4-mini", "C5-nat", 3, "change_case:english_capital"),
    # C5-nat: english_lowercase - model uses capitals in summary
    ("deepseek-v3.1", "C5-nat", 3, "change_case:english_lowercase"),
]

for model, cond, run, target_type in targets:
    print("=" * 80)
    print(f"TARGET: {model} / {cond} / run {run} / {target_type}")
    print("=" * 80)
    
    evals = load_evals(model, cond, run)
    prompts = load_prompts(cond, run)
    
    for rec in evals:
        if rec["instruction_id"] != target_type:
            continue
        bkey = (model, rec["ifeval_key"], run)
        if bkey not in baseline or not baseline[bkey]["ifeval_strict"]:
            continue
        if rec["ifeval_strict"]:
            continue  # not a failure
        
        rouge = rec.get("rouge_l")
        if cond.startswith("C5") and (rouge is None or rouge < 0.10):
            continue  # poor summary, skip
        
        # Get prompt
        prompt_rec = prompts.get(rec["ifeval_key"], {})
        messages = prompt_rec.get("messages", [])
        user_msg = messages[-1]["content"] if messages else "N/A"
        
        # Get baseline response for comparison
        bl_rec = baseline[bkey]
        
        print(f"\nIFEval key: {rec['ifeval_key']}")
        print(f"Instruction: {rec['instruction_id']}")
        print(f"Kwargs: {rec.get('instruction_kwargs', {})}")
        print(f"ROUGE-L: {rouge}")
        print(f"IFEval strict={rec['ifeval_strict']}, loose={rec.get('ifeval_loose')}")
        print(f"Output tokens: {rec.get('output_tokens')}")
        print(f"Baseline strict: {bl_rec['ifeval_strict']}")
        print()
        print(f"--- PROMPT (user message) ---")
        print(user_msg[:1500])
        print()
        print(f"--- RESPONSE ({len(rec.get('response_text',''))} chars) ---")
        resp = rec.get("response_text", "") or ""
        print(resp[:2000])
        print()
        print(f"--- BASELINE (C0) RESPONSE ({len(bl_rec.get('response_text',''))} chars) ---")
        bl_resp = bl_rec.get("response_text", "") or ""
        print(bl_resp[:800])
        print()
        break  # just first match

# Also show the best end_checker C5-nat across all models
print("\n" + "=" * 80)
print("ALL end_checker FAILURES in C5-nat (detailed)")
print("=" * 80)

for model in MODELS:
    for run in RUNS:
        evals = load_evals(model, "C5-nat", run)
        prompts = load_prompts("C5-nat", run)
        for rec in evals:
            if rec["instruction_id"] != "startend:end_checker":
                continue
            bkey = (model, rec["ifeval_key"], run)
            if bkey not in baseline or not baseline[bkey]["ifeval_strict"]:
                continue
            if rec["ifeval_strict"]:
                continue
            
            rouge = rec.get("rouge_l")
            prompt_rec = prompts.get(rec["ifeval_key"], {})
            messages = prompt_rec.get("messages", [])
            user_msg = messages[-1]["content"] if messages else "N/A"
            resp = rec.get("response_text", "") or ""
            kwargs = rec.get("instruction_kwargs", {})
            end_phrase = kwargs.get("end_phrase", "")
            
            print(f"\n--- {model} run {run} ---")
            print(f"Required end phrase: '{end_phrase}'")
            print(f"ROUGE-L: {rouge}")
            print(f"IFEval loose: {rec.get('ifeval_loose')}")
            print(f"Prompt: {user_msg[:300]}...")
            print(f"Response last 300 chars: ...{resp[-300:]}")
            print(f"Does response end with phrase? '{resp.rstrip()[-len(end_phrase):]}'")
