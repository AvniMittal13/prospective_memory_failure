"""Verify C4-5-nat evaluations are valid."""
import json

for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    print(f"\n{model}:")
    for run in [1, 2, 3]:
        path = f"outputs/evaluations/{model}/C4-5-nat_run{run}_eval.jsonl"
        with open(path, encoding="utf-8") as f:
            records = [json.loads(l) for l in f]
        strict = sum(1 for r in records if r.get("ifeval_strict"))
        loose = sum(1 for r in records if r.get("ifeval_loose"))
        tc = [r.get("task_correct") for r in records]
        tc_true = sum(1 for v in tc if v is True)
        tc_false = sum(1 for v in tc if v is False)
        tc_none = sum(1 for v in tc if v is None)
        ga_lens = [len(r.get("gold_answers", [])) for r in records]
        print(f"  run {run}: strict={strict}/{len(records)}, loose={loose}/{len(records)}, "
              f"task_correct: T={tc_true} F={tc_false} None={tc_none}, "
              f"gold_answers sizes: {set(ga_lens)}")
