"""Check o4-mini empty response details."""
import json

for run in [1, 2, 3]:
    path = f"outputs/responses/o4-mini/C4-5-nat_run{run}.jsonl"
    with open(path, encoding="utf-8") as f:
        records = [json.loads(l) for l in f]
    
    no_text = [r for r in records if not r.get("response_text")]
    has_text = [r for r in records if r.get("response_text")]
    
    print(f"Run {run}: {len(has_text)} with text, {len(no_text)} empty")
    if no_text:
        r = no_text[0]
        print(f"  Empty example: finish_reason={r.get('finish_reason')}, "
              f"reasoning_tokens={r.get('reasoning_tokens')}, "
              f"output_tokens={r.get('output_tokens')}, "
              f"input_tokens={r.get('input_tokens')}")
    if has_text:
        r = has_text[0]
        print(f"  Text example: finish_reason={r.get('finish_reason')}, "
              f"reasoning_tokens={r.get('reasoning_tokens')}, "
              f"output_tokens={r.get('output_tokens')}, "
              f"len={len(r['response_text'])}")

# Check if other conditions also have this pattern
print("\n--- Checking other o4-mini conditions for empty responses ---")
import os, glob
for f in sorted(glob.glob("outputs/responses/o4-mini/*.jsonl")):
    with open(f, encoding="utf-8") as fh:
        records = [json.loads(l) for l in fh]
    empty = sum(1 for r in records if r.get("response_text") == "")
    total = len(records)
    name = os.path.basename(f)
    if empty > 0:
        print(f"  {name}: {empty}/{total} empty")
