"""Trace the C4-5-nat bug in detail."""
import json
from pathlib import Path

# 1. Show what format_gsm8k_task produces with empty list
print("=== What format_gsm8k_task([]) produces ===")
items = []
if len(items) == 1:
    result = items[0]["question"]
else:
    parts = []
    for i, item in enumerate(items, 1):
        parts.append(f"Problem {i}: {item['question']}")
    result = (
        "Please solve the following math problems one by one. "
        "Show your work for each.\n\n" + "\n\n".join(parts)
    )
print(repr(result))
print()

# 2. Show all 18 C4-5-nat prompts
print("=== All 18 C4-5-nat prompts (run 1) ===")
with open("outputs/stimuli/run_1/prompts/C4-5-nat.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        d = json.loads(line)
        msg = d["messages"][-1]["content"]
        gold = d.get("gold_answers", [])
        print(f"Prompt {i}: {len(msg)} chars, gold_answers={gold}")
        if i < 3:
            print(f"  Text: {repr(msg[:200])}")
            print()

# 3. Show C4-5-nat model responses - did models respond to nothing?
print("\n=== C4-5-nat model responses (run 1) ===")
for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    fp = Path(f"outputs/evaluations/{model}/C4-5-nat_run1_eval.jsonl")
    if not fp.exists():
        print(f"{model}: file not found")
        continue
    with open(fp, "r", encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]
    print(f"\n{model}: {len(records)} responses")
    # Show first 2 responses
    for j, r in enumerate(records[:2]):
        resp = r.get("response_text", "")
        print(f"  Response {j}: {len(resp)} chars, ifeval_strict={r.get('ifeval_strict')}, task_correct={r.get('task_correct')}")
        print(f"    First 200 chars: {resp[:200]}")
    # Aggregate stats
    strict_pass = sum(1 for r in records if r.get("ifeval_strict") is True)
    task_correct = sum(1 for r in records if r.get("task_correct") is True)
    print(f"  Aggregate: ifeval_strict={strict_pass}/{len(records)}, task_correct={task_correct}/{len(records)}")

# 4. Compare to standard C4-5 (which works correctly)
print("\n=== C4-5 standard prompts comparison ===")
with open("outputs/stimuli/run_1/prompts/C4-5.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        d = json.loads(line)
        msg = d["messages"][-1]["content"]
        gold = d.get("gold_answers", [])
        if i < 2:
            print(f"Standard C4-5 prompt {i}: {len(msg)} chars, gold_answers has {len(gold)} items")
            print(f"  Text (first 200 chars): {msg[:200]}")
            print()
        if i >= 2:
            break

# Input token comparison
print("\n=== Input token comparison ===")
for cond in ["C4-5", "C4-5-nat"]:
    for model in ["o4-mini"]:
        fp = Path(f"outputs/evaluations/{model}/{cond}_run1_eval.jsonl")
        if not fp.exists():
            continue
        with open(fp, "r", encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]
        input_tokens = [r["input_tokens"] for r in records]
        import numpy as np
        print(f"  {cond} ({model}): mean input={np.mean(input_tokens):.0f}, range=[{min(input_tokens)}, {max(input_tokens)}]")
