"""Check full message structure of fixed C4-5-nat prompt."""
import json

with open("outputs/stimuli/run_1/prompts/C4-5-nat.jsonl") as f:
    p = json.loads(f.readline())

print(f"Messages: {len(p['messages'])}")
for m in p["messages"]:
    print(f"\n  [{m['role']}] {len(m['content'])} chars:")
    print(f"  {m['content'][:500]}")
print(f"\ngold_answers: {p['gold_answers']}")
