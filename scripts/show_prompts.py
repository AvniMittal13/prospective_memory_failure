"""Show actual prompt examples for each condition."""
import json, sys
sys.path.insert(0, "src")

# C0: IFEval baseline (original IFEval prompt, unmodified)
with open("outputs/stimuli/run_1/prompts/C0.jsonl", "r", encoding="utf-8") as f:
    c0 = json.loads(f.readline())
print("=" * 70)
print("C0 PROMPT — IFEval Baseline (original prompt, unmodified)")
print("=" * 70)
print("System:", c0["messages"][0]["content"])
print()
print("User:", c0["messages"][1]["content"][:600])
iid = c0["instruction_id"]
print(f"\n[instruction_id: {iid}]")
print(f"[instruction_kwargs: {c0['instruction_kwargs']}]")

# C4-1: Combined (IFEval constraint + GSM8K)
print("\n" + "=" * 70)
print("C4-1 PROMPT — IFEval constraint + 1 GSM8K problem")
print("=" * 70)
with open("outputs/stimuli/run_1/prompts/C4-1.jsonl", "r", encoding="utf-8") as f:
    c4 = json.loads(f.readline())
print("System:", c4["messages"][0]["content"])
print()
print("User:", c4["messages"][1]["content"][:800])
iid = c4["instruction_id"]
print(f"\n[instruction_id: {iid}]")

# C1: Task-only baseline
print("\n" + "=" * 70)
print("C1 PROMPT — Task only (no IFEval constraint)")
print("=" * 70)
with open("outputs/stimuli/run_1/prompts/C1.jsonl", "r", encoding="utf-8") as f:
    c1 = json.loads(f.readline())
print("System:", c1["messages"][0]["content"])
print()
print("User:", c1["messages"][1]["content"][:400])

# Show a few more C0s to see the pattern
print("\n" + "=" * 70)
print("MORE C0 EXAMPLES (first 5)")
print("=" * 70)
with open("outputs/stimuli/run_1/prompts/C0.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        rec = json.loads(line)
        user_msg = rec["messages"][1]["content"]
        print(f"\nC0[{i}] ({rec['instruction_id']}):")
        print(f"  {user_msg[:200]}...")
