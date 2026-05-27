"""Debug: inspect new C4-5-nat response structure."""
import json

with open("outputs/responses/o4-mini/C4-5-nat_run1.jsonl") as f:
    records = [json.loads(l) for l in f]

r = records[0]
print("Response keys:", list(r.keys()))
print()

# Show messages
msgs = r.get("messages", [])
print(f"{len(msgs)} messages:")
for m in msgs:
    role = m["role"]
    content = m["content"]
    print(f"  [{role}] {len(content)} chars: {content[:200]}")

print()
print(f"response_text: {len(r.get('response_text', ''))} chars")
print(r.get("response_text", "")[:300])

# Check eval file
print("\n--- Eval file ---")
with open("outputs/evaluations/o4-mini/C4-5-nat_run1_eval.jsonl") as f:
    evals = [json.loads(l) for l in f]

e = evals[0]
print("Eval keys:", list(e.keys()))
print(f"ifeval_strict: {e.get('ifeval_strict')}")
print(f"ifeval_loose: {e.get('ifeval_loose')}")
print(f"task_correct: {e.get('task_correct')}")
print(f"task_all_correct: {e.get('task_all_correct')}")
print(f"gold_answers: {e.get('gold_answers')}")
print(f"instruction_id: {e.get('instruction_id')}")
print(f"instruction_kwargs: {e.get('instruction_kwargs')}")
print(f"condition: {e.get('condition')}")
print(f"benchmark: {e.get('benchmark')}")
