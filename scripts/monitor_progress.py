"""Monitor experiment progress across all models and conditions."""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.config.settings import ExperimentConfig
from promem.config.models import MODEL_REGISTRY
from promem.config.conditions import Condition

config = ExperimentConfig()
responses_dir = PROJECT_ROOT / "outputs" / "responses"
stimuli_dir = PROJECT_ROOT / "outputs" / "stimuli"

conditions = [c.value for c in Condition]
total_expected = 0
total_done = 0

for model_id in MODEL_REGISTRY:
    model_dir = responses_dir / model_id
    print(f"\n{'='*50}")
    print(f"Model: {model_id}")
    print(f"{'='*50}")

    for cond in conditions:
        runs = [1] if cond == "C1" else [1, 2, 3]
        for run_num in runs:
            prompt_file = stimuli_dir / f"run_{run_num}" / "prompts" / f"{cond}.jsonl"
            if not prompt_file.exists():
                continue

            with open(prompt_file, "r", encoding="utf-8") as f:
                expected = sum(1 for l in f if l.strip())
            total_expected += expected

            response_file = model_dir / f"{cond}_run{run_num}.jsonl"
            done = 0
            errors = 0
            if response_file.exists():
                with open(response_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            done += 1
                            rec = json.loads(line)
                            if rec.get("error"):
                                errors += 1
            total_done += done

            status = "✓" if done >= expected else f"{done}/{expected}"
            err_str = f" ({errors} errors)" if errors else ""
            print(f"  {cond} run{run_num}: {status}{err_str}")

print(f"\n{'='*50}")
print(f"TOTAL: {total_done}/{total_expected} ({total_done/total_expected*100:.1f}%)" if total_expected > 0 else "No prompts found")
