"""Check o4-mini responses without text."""
import json

for run in [1, 2, 3]:
    path = f"outputs/responses/o4-mini/C4-5-nat_run{run}.jsonl"
    with open(path, encoding="utf-8") as f:
        records = [json.loads(l) for l in f]
    
    no_text = [r for r in records if not r.get("response_text")]
    print(f"Run {run}: {len(no_text)} without text")
    for r in no_text[:2]:
        print(f"  response_text={repr(r.get('response_text'))}")
        print(f"  error={repr(r.get('error'))}")
        # Check if there's any content at all
        keys_with_values = {k: type(v).__name__ for k, v in r.items() if k not in ['messages']}
        print(f"  fields: {keys_with_values}")
