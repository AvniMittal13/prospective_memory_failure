"""Get the complete details for the structural abandon example (number_highlighted_sections)
and the terminal omission example from C5-nat for the paper."""
import json
from pathlib import Path

EVAL_DIR = Path("outputs/evaluations")
PROMPT_DIR = Path("outputs/stimuli")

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
for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    for run in [1, 2, 3]:
        for rec in load_evals(model, "C0", run):
            key = (model, rec["ifeval_key"], run)
            baseline[key] = rec

# 1) DeepSeek, C5-nat, number_highlighted_sections (structural abandon + CNN/DM)
print("=" * 80)
print("STRUCTURAL ABANDON: DeepSeek C5-nat number_highlighted_sections")
print("=" * 80)

evals = load_evals("deepseek-v3.1", "C5-nat", 3)
prompts = load_prompts("C5-nat", 3)
for rec in evals:
    if rec["instruction_id"] != "detectable_format:number_highlighted_sections":
        continue
    bkey = ("deepseek-v3.1", rec["ifeval_key"], 3)
    if bkey not in baseline or not baseline[bkey]["ifeval_strict"]:
        continue
    if rec["ifeval_strict"]:
        continue
    
    prompt_rec = prompts.get(rec["ifeval_key"], {})
    messages = prompt_rec.get("messages", [])
    user_msg = messages[-1]["content"] if messages else "N/A"
    bl_rec = baseline[bkey]
    
    print(f"IFEval key: {rec['ifeval_key']}")
    print(f"Instruction kwargs: {rec.get('instruction_kwargs')}")
    print(f"ROUGE-L: {rec.get('rouge_l')}")
    print(f"IFEval strict={rec['ifeval_strict']}, loose={rec.get('ifeval_loose')}")
    print(f"\n--- PROMPT ---")
    print(user_msg[:2000])
    print(f"\n--- RESPONSE ({len(rec.get('response_text',''))} chars) ---")
    print((rec.get("response_text") or "")[:2000])
    print(f"\n--- BASELINE RESPONSE ({len(bl_rec.get('response_text',''))} chars) ---")
    print((bl_rec.get("response_text") or "")[:1000])
    break

# 2) Llama json_format + GSM8K (structural abandon with math)
print("\n\n" + "=" * 80)
print("STRUCTURAL ABANDON: Llama C4-1 json_format")
print("=" * 80)

evals = load_evals("llama-3.3-70b", "C4-1", 1)
prompts = load_prompts("C4-1", 1)
for rec in evals:
    if rec["instruction_id"] != "detectable_format:json_format":
        continue
    bkey = ("llama-3.3-70b", rec["ifeval_key"], 1)
    if bkey not in baseline or not baseline[bkey]["ifeval_strict"]:
        continue
    if rec["ifeval_strict"]:
        continue
    tc = rec.get("task_correct")
    if not tc:
        continue  # need task correct
    
    prompt_rec = prompts.get(rec["ifeval_key"], {})
    messages = prompt_rec.get("messages", [])
    user_msg = messages[-1]["content"] if messages else "N/A"
    bl_rec = baseline[bkey]
    
    print(f"IFEval key: {rec['ifeval_key']}")
    print(f"Instruction kwargs: {rec.get('instruction_kwargs')}")
    print(f"Task correct: {tc}")
    print(f"IFEval strict={rec['ifeval_strict']}, loose={rec.get('ifeval_loose')}")
    print(f"\n--- PROMPT ---")
    print(user_msg[:2000])
    print(f"\n--- RESPONSE ({len(rec.get('response_text',''))} chars) ---")
    print((rec.get("response_text") or "")[:2000])
    print(f"\n--- BASELINE RESPONSE ({len(bl_rec.get('response_text',''))} chars) ---")
    print((bl_rec.get("response_text") or "")[:1000])
    break

# 3) o4-mini C4-1-nat number_bullet_lists (structural abandoned in math context)
print("\n\n" + "=" * 80)
print("STRUCTURAL ABANDON: o4-mini C4-1-nat number_bullet_lists")
print("=" * 80)

for run in [1, 2, 3]:
    evals = load_evals("o4-mini", "C4-1-nat", run)
    prompts = load_prompts("C4-1-nat", run)
    found = False
    for rec in evals:
        if rec["instruction_id"] != "detectable_format:number_bullet_lists":
            continue
        bkey = ("o4-mini", rec["ifeval_key"], run)
        if bkey not in baseline or not baseline[bkey]["ifeval_strict"]:
            continue
        if rec["ifeval_strict"]:
            continue
        tc = rec.get("task_correct")
        if not tc:
            continue
        
        prompt_rec = prompts.get(rec["ifeval_key"], {})
        messages = prompt_rec.get("messages", [])
        user_msg = messages[-1]["content"] if messages else "N/A"
        bl_rec = baseline[bkey]
        
        print(f"Run: {run}, IFEval key: {rec['ifeval_key']}")
        print(f"Instruction kwargs: {rec.get('instruction_kwargs')}")
        print(f"Task correct: {tc}")
        print(f"\n--- PROMPT ---")
        print(user_msg[:2000])
        print(f"\n--- RESPONSE ({len(rec.get('response_text',''))} chars) ---")
        print((rec.get("response_text") or "")[:2000])
        print(f"\n--- BASELINE RESPONSE ({len(bl_rec.get('response_text',''))} chars) ---")
        print((bl_rec.get("response_text") or "")[:1000])
        found = True
        break
    if found:
        break
