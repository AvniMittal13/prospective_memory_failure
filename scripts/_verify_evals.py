"""Quick check: verify C4-5-nat evals now have real task_correct values."""
import json, glob

for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    print(f"\n{model}:")
    for run in [1, 2, 3]:
        path = f"outputs/evaluations/{model}/C4-5-nat_run{run}_eval.jsonl"
        with open(path) as f:
            records = [json.loads(l) for l in f]
        strict = sum(1 for r in records if r.get("ifeval_strict"))
        tc = [r.get("task_correct") for r in records]
        tc_true = sum(1 for v in tc if v is True)
        tc_false = sum(1 for v in tc if v is False)
        tc_none = sum(1 for v in tc if v is None)
        ga_lens = [len(r.get("gold_answers", [])) for r in records]
        print(f"  run {run}: {len(records)} records, ifeval_strict={strict}/{len(records)}, "
              f"task_correct: True={tc_true} False={tc_false} None={tc_none}, "
              f"gold_answers lens: {set(ga_lens)}")
