"""Show response examples and evaluation results side-by-side."""
import json, sys
sys.path.insert(0, "src")

def show_eval(path, label, n=3):
    print(f"\n{'='*70}")
    print(f"{label}")
    print(f"{'='*70}")
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            rec = json.loads(line)
            resp = rec.get("response_text", "")
            resp_preview = (resp[:150] + "...") if resp and len(resp) > 150 else resp
            iid = rec.get("instruction_id", "N/A")
            strict = rec.get("ifeval_strict")
            loose = rec.get("ifeval_loose")
            task = rec.get("task_correct")
            print(f"\n[{i}] instruction: {iid}")
            print(f"    ifeval_strict={strict}, ifeval_loose={loose}, task_correct={task}")
            print(f"    response: {resp_preview}")

# o4-mini C0 (baseline)
show_eval("outputs/evaluations/o4-mini/C0_run1_eval.jsonl", "o4-mini C0 (IFEval baseline)")

# o4-mini C4-1 (combined)
show_eval("outputs/evaluations/o4-mini/C4-1_run1_eval.jsonl", "o4-mini C4-1 (IFEval + GSM8K)")

# Count strict compliance per condition for o4-mini
print(f"\n{'='*70}")
print("o4-mini COMPLIANCE BREAKDOWN")
print(f"{'='*70}")
import glob
for cond in ["C0", "C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]:
    files = sorted(glob.glob(f"outputs/evaluations/o4-mini/{cond}_run*_eval.jsonl"))
    total = 0
    passed = 0
    failed_examples = []
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                s = rec.get("ifeval_strict")
                if s is not None:
                    total += 1
                    if s:
                        passed += 1
                    elif len(failed_examples) < 2:
                        failed_examples.append(rec)
    rate = passed / total if total else 0
    print(f"\n{cond}: {passed}/{total} = {rate:.1%}")
    for fe in failed_examples:
        resp = fe.get("response_text", "")[:120]
        print(f"  FAIL [{fe.get('instruction_id')}]: {resp}...")
