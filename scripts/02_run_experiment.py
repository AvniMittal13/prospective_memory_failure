"""Step 2: Run experiment — execute API calls for specified models/conditions.

Usage:
    python scripts/02_run_experiment.py --model o4-mini
    python scripts/02_run_experiment.py --model o4-mini --condition C4-1 --run 1
    python scripts/02_run_experiment.py --all

Supports resumption: if killed mid-run, re-executing the same command
will skip already-completed prompts.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
load_dotenv(PROJECT_ROOT / ".env")

from promem.config.settings import ExperimentConfig
from promem.config.models import MODEL_REGISTRY
from promem.config.conditions import Condition, CONDITION_SPECS
from promem.clients.factory import create_client
from promem.runner.engine import ExperimentRunner
from promem.runner.rate_limiter import AdaptiveRateLimiter


def load_prompts(path: Path) -> list[dict]:
    """Load prompts from a JSONL file."""
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    return prompts


async def run_model(model_id: str, conditions: list[str], runs: list[int]):
    """Run specified conditions and runs for a single model."""
    config = ExperimentConfig()
    model_config = MODEL_REGISTRY[model_id]

    print(f"\n{'='*60}")
    print(f"Model: {model_config.name}")
    print(f"Conditions: {conditions}")
    print(f"Runs: {runs}")
    print(f"{'='*60}")

    # Create client and rate limiter
    client = create_client(model_config)
    rate_limiter = AdaptiveRateLimiter(
        requests_per_minute=20 if model_config.is_reasoning else 60
    )
    runner = ExperimentRunner(client, model_config, config, rate_limiter)

    try:
        for condition in conditions:
            spec = CONDITION_SPECS.get(Condition(condition))
            condition_runs = runs if condition != "C1" else [1]  # C1 only has 1 run

            for run_num in condition_runs:
                if run_num > config.num_runs:
                    continue

                # Load prompts
                prompts_path = (
                    config.get_stimuli_path(run_num) / "prompts" / f"{condition}.jsonl"
                )
                if not prompts_path.exists():
                    print(f"  Skipping {condition} run {run_num}: {prompts_path} not found")
                    continue

                prompts = load_prompts(prompts_path)
                print(f"\n--- {condition} run {run_num}: {len(prompts)} prompts ---")

                # Output path
                output_path = (
                    config.get_responses_path(model_id)
                    / f"{condition}_run{run_num}.jsonl"
                )

                await runner.run_condition(prompts, output_path, run_num)

    finally:
        await client.close()

    print(f"\nModel {model_config.name} complete!")


def parse_args():
    parser = argparse.ArgumentParser(description="Run ProMem experiment")
    parser.add_argument(
        "--model",
        type=str,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model to run",
    )
    parser.add_argument(
        "--condition",
        type=str,
        nargs="+",
        default=None,
        help="Conditions to run (e.g., C0 C2 C4-1). Default: all.",
    )
    parser.add_argument(
        "--run",
        type=int,
        nargs="+",
        default=None,
        help="Run numbers (e.g., 1 2 3). Default: all.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all models, all conditions, all runs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = ExperimentConfig()

    all_conditions = [c.value for c in Condition]
    all_runs = list(range(1, config.num_runs + 1))

    conditions = args.condition or all_conditions
    runs = args.run or all_runs

    if args.all:
        models = list(MODEL_REGISTRY.keys())
    elif args.model:
        models = [args.model]
    else:
        print("Error: specify --model or --all")
        sys.exit(1)

    for model_id in models:
        asyncio.run(run_model(model_id, conditions, runs))

    print("\nAll models complete!")


if __name__ == "__main__":
    main()
