"""Verify the C4-5-nat fix: prompts should now have 5 gold answers each."""
import json

for run in [1, 2, 3]:
    path = f"outputs/stimuli/run_{run}/prompts/C4-5-nat.jsonl"
    with open(path) as f:
        prompts = [json.loads(l) for l in f]
    print(f"Run {run}: {len(prompts)} prompts")
    for i, p in enumerate(prompts[:3]):
        ga = p["gold_answers"]
        text = p["messages"][0]["content"]
        print(f"  Prompt {i}: {len(ga)} gold_answers={ga}, text={len(text)} chars")
        print(f"    First 250 chars: {text[:250]}")
    # Verify ALL prompts have 5 answers
    all_ok = all(len(p["gold_answers"]) == 5 for p in prompts)
    print(f"  All 18 have 5 gold_answers: {all_ok}")
    print()
