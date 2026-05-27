import json

# Compare prompt sizes across conditions
conditions = ["C4-5", "C4-5-nat", "C4-3", "C4-3-nat", "C4-1", "C4-1-nat"]
for cond in conditions:
    f = f"outputs/stimuli/run_1/prompts/{cond}.jsonl"
    try:
        with open(f, encoding="utf-8") as fh:
            records = [json.loads(l) for l in fh]
        chars = [sum(len(m["content"]) for m in r["messages"]) for r in records]
        avg_chars = sum(chars) / len(chars)
        print(f"{cond}: {len(records)} prompts, avg {avg_chars:.0f} chars")
    except FileNotFoundError:
        print(f"{cond}: NOT FOUND")

print()
print("--- Checking C4-5-nat response input_tokens ---")
for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    f = f"outputs/responses/{model}/C4-5-nat_run1.jsonl"
    try:
        with open(f, encoding="utf-8") as fh:
            records = [json.loads(l) for l in fh]
        input_toks = [r.get("input_tokens", 0) for r in records]
        avg_inp = sum(input_toks) / len(input_toks) if input_toks else 0
        print(f"  {model}: {len(records)} responses, avg input_tokens={avg_inp:.1f}")
        # Show first record detail
        r0 = records[0]
        print(f"    first: input_tokens={r0.get('input_tokens')}, output_tokens={r0.get('output_tokens')}")
    except FileNotFoundError:
        print(f"  {model}: NOT FOUND")
