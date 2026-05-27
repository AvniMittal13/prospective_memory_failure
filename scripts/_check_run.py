"""Quick check: are responses real or errors?"""
import json

for model in ["o4-mini"]:
    print(f"\n{model}:")
    for run in [1, 2, 3]:
        path = f"outputs/responses/{model}/C4-5-nat_run{run}.jsonl"
        with open(path) as f:
            records = [json.loads(l) for l in f]
        
        has_text = sum(1 for r in records if r.get("response_text"))
        has_error = sum(1 for r in records if r.get("error"))
        
        print(f"  run {run}: {len(records)} records, with_text={has_text}, with_error={has_error}")
        
        if has_text > 0:
            r0 = next(r for r in records if r.get("response_text"))
            print(f"    First response: {len(r0['response_text'])} chars")
            print(f"    {r0['response_text'][:200]}")
        if has_error > 0:
            r0 = next(r for r in records if r.get("error"))
            print(f"    First error: {r0['error'][:300]}")
