"""Quick check: are C4-5-nat responses valid?"""
import json, os

for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    for run in [1, 2, 3]:
        path = f"outputs/responses/{model}/C4-5-nat_run{run}.jsonl"
        if not os.path.exists(path):
            print(f"{model} run {run}: MISSING")
            continue
        with open(path, encoding="utf-8") as f:
            records = [json.loads(l) for l in f]
        ok = sum(1 for r in records if r.get("response_text"))
        err = sum(1 for r in records if r.get("error"))
        print(f"{model} run {run}: {len(records)} records, ok={ok}, err={err}")
        if ok > 0:
            r0 = next(r for r in records if r.get("response_text"))
            print(f"  Sample: {len(r0['response_text'])} chars")
        if err > 0:
            r0 = next(r for r in records if r.get("error"))
            print(f"  Error: {r0['error'][:200]}")
