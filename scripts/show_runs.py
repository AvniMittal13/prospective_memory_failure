"""Show what differs between run_1, run_2, run_3 for same condition."""
import json, sys
sys.path.insert(0, "src")

# Show the SAME IFEval instruction paired with DIFFERENT benchmark items across runs
for run in [1, 2, 3]:
    path = f"outputs/stimuli/run_{run}/prompts/C4-1.jsonl"
    with open(path, "r", encoding="utf-8") as f:
        rec = json.loads(f.readline())  # first prompt
    user_msg = rec["messages"][1]["content"]
    # Extract just the task part (after "following task:")
    task_start = user_msg.find("following task:\n\n") + len("following task:\n\n")
    task_end = user_msg.find("\n\nPlease provide")
    task = user_msg[task_start:task_end][:150]
    print(f"Run {run}, C4-1[0]:")
    print(f"  IFEval instruction: {rec['instruction_id']}")
    print(f"  GSM8K task: {task}...")
    print()

# Show that the IFEval POOL is the same across runs
print("=" * 60)
print("IFEval samples are the SAME pool across runs:")
for run in [1, 2, 3]:
    path = f"outputs/stimuli/run_{run}/ifeval_samples.jsonl"
    with open(path, "r", encoding="utf-8") as f:
        first = json.loads(f.readline())
    print(f"  Run {run} first IFEval: key={first['ifeval_key']}, type={first['instruction_id']}")

# Show that benchmark samples DIFFER across runs
print()
print("Benchmark samples DIFFER across runs:")
for run in [1, 2, 3]:
    path = f"outputs/stimuli/run_{run}/gsm8k_singles.jsonl"
    with open(path, "r", encoding="utf-8") as f:
        first = json.loads(f.readline())
    print(f"  Run {run} first GSM8K: {first['question'][:80]}...")

print()
print("=" * 60)
print("Seeds per run:", [42, 137, 256])
