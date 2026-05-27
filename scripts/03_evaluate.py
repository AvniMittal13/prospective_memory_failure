"""Step 3: Evaluate — run IFEval checkers and task verifiers on raw responses.

Usage:
    python scripts/03_evaluate.py
    python scripts/03_evaluate.py --model o4-mini
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.config.settings import ExperimentConfig
from promem.config.models import MODEL_REGISTRY
from promem.evaluation.pipeline import evaluate_batch


def main():
    parser = argparse.ArgumentParser(description="Evaluate ProMem responses")
    parser.add_argument("--model", type=str, default=None, help="Specific model to evaluate")
    args = parser.parse_args()

    config = ExperimentConfig()
    responses_dir = PROJECT_ROOT / config.responses_dir
    evaluations_dir = PROJECT_ROOT / config.evaluations_dir

    models = [args.model] if args.model else list(MODEL_REGISTRY.keys())

    for model_id in models:
        model_responses = responses_dir / model_id
        if not model_responses.exists():
            print(f"Skipping {model_id}: no responses found")
            continue

        print(f"\nEvaluating {model_id}...")
        model_eval_dir = evaluations_dir / model_id
        model_eval_dir.mkdir(parents=True, exist_ok=True)

        for response_file in sorted(model_responses.glob("*.jsonl")):
            eval_file = model_eval_dir / f"{response_file.stem}_eval.jsonl"
            print(f"  {response_file.name} -> {eval_file.name}", end=" ")
            count = evaluate_batch(response_file, eval_file)
            print(f"({count} records)")

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
