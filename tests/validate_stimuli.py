"""Validate all prepared stimuli files."""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

stimuli_dir = Path("outputs/stimuli")

total_prompts = 0
for run in [1, 2, 3]:
    run_dir = stimuli_dir / f"run_{run}"
    prompts_dir = run_dir / "prompts"
    print(f"=== Run {run} ===")

    # Check sample files
    for sample_file in sorted(run_dir.glob("*.jsonl")):
        with open(sample_file, "r", encoding="utf-8") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        print(f"  Samples: {sample_file.name}: {len(lines)} items")

    # Check prompt files
    for p in sorted(prompts_dir.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        total_prompts += len(lines)

        # Validate structure
        for i, prompt in enumerate(lines):
            assert "messages" in prompt, f"{p.name}[{i}] missing messages"
            assert "condition" in prompt, f"{p.name}[{i}] missing condition"
            assert len(prompt["messages"]) >= 2, f"{p.name}[{i}] needs >= 2 messages"
            assert prompt["messages"][0]["role"] == "system"
            assert prompt["messages"][1]["role"] == "user"

        print(f"  Prompts: {p.name}: {len(lines)} prompts (all valid)")
    print()

print(f"Total prompts across all runs: {total_prompts}")
print("All stimuli validated successfully!")
