"""
Check what task_correct looks like for C5/C5-nat, C2/C2-nat, C3/C3-nat
and find the best qualitative examples across all conditions.
"""
import json
from pathlib import Path
from collections import defaultdict

EVAL_DIR = Path("outputs/evaluations")

def load_evals(model, condition, run):
    f = EVAL_DIR / model / f"{condition}_run{run}_eval.jsonl"
    if not f.exists():
        return []
    with open(f, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]

# Check task_correct field type for different benchmarks
print("=== task_correct field type by condition ===")
for cond in ["C2", "C2-nat", "C3", "C3-nat", "C4-1", "C4-1-nat", "C5", "C5-nat"]:
    recs = load_evals("deepseek-v3.1", cond, 1)
    if recs:
        r = recs[0]
        tc = r.get("task_correct")
        rouge = r.get("rouge_l")
        bm = r.get("benchmark")
        print(f"  {cond:10s}: benchmark={bm}, task_correct={type(tc).__name__}={tc}, rouge_l={rouge}")

print()

# Now: for C5/C5-nat, task_correct is probably None or always False
# But ROUGE-L exists. Let's look at forgetting failures where ROUGE-L > 0.3 (decent summary)
MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]
RUNS = [1, 2, 3]

# Build baseline
baseline = {}
for model in MODELS:
    for run in RUNS:
        for rec in load_evals(model, "C0", run):
            key = (model, rec["ifeval_key"], run)
            baseline[key] = rec["ifeval_strict"]

# Collect all failures with rich info
all_failures = []
for model in MODELS:
    for cond in ["C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat",
                 "C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]:
        for run in RUNS:
            for rec in load_evals(model, cond, run):
                bkey = (model, rec["ifeval_key"], run)
                if bkey not in baseline:
                    continue
                if baseline[bkey] and not rec["ifeval_strict"]:
                    tc = rec.get("task_correct")
                    tac = rec.get("task_all_correct")
                    rouge = rec.get("rouge_l")
                    bm = rec.get("benchmark", "")
                    
                    # Determine if task was done well
                    if bm == "cnndm":
                        task_ok = rouge is not None and rouge > 0.15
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
                        "instruction_kwargs": rec.get("instruction_kwargs", {}),
                        "task_ok": task_ok,
                        "task_correct": tc,
                        "rouge_l": rouge,
                        "benchmark": bm,
                        "ifeval_strict": rec["ifeval_strict"],
                        "ifeval_loose": rec.get("ifeval_loose"),
                        "output_tokens": rec.get("output_tokens", 0),
                        "response_text": rec.get("response_text", ""),
                        "gold_answers": rec.get("gold_answers", []),
                    })

print(f"Total forgetting failures: {len(all_failures)}")
print(f"  With task done well: {sum(1 for f in all_failures if f['task_ok'])}")
print()

# C5/C5-nat with ROUGE-L check
c5_all = [f for f in all_failures if f["condition"] in ("C5", "C5-nat")]
c5_task_ok = [f for f in c5_all if f["task_ok"]]
print(f"C5/C5-nat failures: {len(c5_all)}, with good ROUGE-L (>0.15): {len(c5_task_ok)}")

# ROUGE-L distribution for C5-nat failures
print("\nC5-nat ROUGE-L distribution:")
c5nat = [f for f in c5_all if f["condition"] == "C5-nat"]
rouges = [f["rouge_l"] for f in c5nat if f["rouge_l"] is not None]
if rouges:
    rouges.sort()
    print(f"  min={min(rouges):.3f}, median={rouges[len(rouges)//2]:.3f}, max={max(rouges):.3f}")
    print(f"  >0.15: {sum(1 for r in rouges if r > 0.15)}/{len(rouges)}")

print("\nC5 (reminder) ROUGE-L distribution in failures:")
c5rem = [f for f in c5_all if f["condition"] == "C5"]
rouges_r = [f["rouge_l"] for f in c5rem if f["rouge_l"] is not None]
if rouges_r:
    rouges_r.sort()
    print(f"  min={min(rouges_r):.3f}, median={rouges_r[len(rouges_r)//2]:.3f}, max={max(rouges_r):.3f}")

# Now print BEST C5-nat examples (good ROUGE + clear forgetting)
print("\n" + "=" * 70)
print("BEST C5-NAT EXAMPLES (task done well + clear forgetting)")
print("=" * 70)

c5nat_good = [f for f in c5nat if f["task_ok"]]
c5nat_good.sort(key=lambda x: -(x["rouge_l"] or 0))  # best ROUGE first

seen_types = set()
for i, f in enumerate(c5nat_good):
    itype = f["instruction_id"]
    if itype in seen_types:
        continue
    seen_types.add(itype)
    
    print(f"\n--- Example: {itype} ---")
    print(f"Model: {f['model']}, Run: {f['run']}, Condition: {f['condition']}")
    print(f"ROUGE-L: {f['rouge_l']:.3f}")
    print(f"IFEval strict={f['ifeval_strict']}, loose={f['ifeval_loose']}")
    print(f"Instruction kwargs: {f['instruction_kwargs']}")
    print(f"Output tokens: {f['output_tokens']}")
    resp = f["response_text"] or ""
    print(f"Response ({len(resp)} chars, first 1000):")
    print(resp[:1000])
    print()

# Also look at C2-nat, C3-nat examples with task correct
print("\n" + "=" * 70)
print("BEST EXAMPLES FROM OTHER CONDITIONS")
print("=" * 70)

# C2=TriviaQA, C3=MMLU: task_correct might be None for these
for cond in ["C2-nat", "C3-nat"]:
    cond_f = [f for f in all_failures if f["condition"] == cond and f["task_ok"]]
    print(f"\n{cond}: {len(cond_f)} failures with task correct")
    
    seen_types = set()
    for f in sorted(cond_f, key=lambda x: x["instruction_id"]):
        itype = f["instruction_id"]
        if itype in seen_types:
            continue
        seen_types.add(itype)
        
        print(f"  {itype}: model={f['model']}, task_correct={f['task_correct']}")
        resp = f["response_text"] or ""
        # Brief preview
        if resp:
            print(f"    Response preview: {resp[:200]}...")
        print()
