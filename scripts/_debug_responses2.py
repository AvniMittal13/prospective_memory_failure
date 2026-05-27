"""Debug: check response_text and error fields for all C4-5-nat responses."""
import json

for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    print(f"\n{model}:")
    for run in [1, 2, 3]:
        path = f"outputs/responses/{model}/C4-5-nat_run{run}.jsonl"
        with open(path) as f:
            records = [json.loads(l) for l in f]
        
        has_text = sum(1 for r in records if r.get("response_text"))
        has_error = sum(1 for r in records if r.get("error"))
        no_text = sum(1 for r in records if r.get("response_text") is None)
        
        print(f"  run {run}: {len(records)} records, with_text={has_text}, no_text={no_text}, with_error={has_error}")
        
        # Show first few errors or empty responses
        for i, r in enumerate(records[:3]):
            err = r.get("error")
            txt = r.get("response_text")
            print(f"    [{i}] error={err}, response_text={'None' if txt is None else f'{len(txt)} chars'}")
