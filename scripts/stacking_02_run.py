"""Step 2 – Stacking experiment: run API calls for all stacking prompts.

Iterates over all cell JSONL files under outputs/stimuli/stacking/{safe,tension}/
and runs them through each model. Supports full resumption.

Usage:
    python scripts/stacking_02_run.py --model o4-mini
    python scripts/stacking_02_run.py --all
    python scripts/stacking_02_run.py --model deepseek-v3.1 --group safe
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
load_dotenv(PROJECT_ROOT / ".env")

from promem.config.settings import ExperimentConfig
from promem.config.models import MODEL_REGISTRY
from promem.clients.factory import create_client
from promem.runner.engine import ExperimentRunner
from promem.runner.rate_limiter import AdaptiveRateLimiter


def load_prompts(path: Path) -> list[dict]:
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    return prompts


def discover_cells(stacking_dir: Path, group: str | None = None) -> list[Path]:
    """Find all cell JSONL files."""
    cells = []
    for sub in ["safe", "tension"]:
        if group and sub != group:
            continue
        d = stacking_dir / sub
        if d.exists():
            cells.extend(sorted(d.glob("*.jsonl")))
    return cells


async def run_model(model_id: str, group: str | None = None):
    """Run all stacking cells for a single model."""
    config = ExperimentConfig()
    model_config = MODEL_REGISTRY[model_id]
    stacking_dir = PROJECT_ROOT / "outputs" / "stimuli" / "stacking"

    cells = discover_cells(stacking_dir, group)
    if not cells:
        print(f"No stacking cells found in {stacking_dir}")
        return

    print(f"\n{'='*60}")
    print(f"Model: {model_config.name}")
    print(f"Cells: {len(cells)}")
    print(f"{'='*60}")

    client = create_client(model_config)
    rate_limiter = AdaptiveRateLimiter(
        requests_per_minute=20 if model_config.is_reasoning else 60
    )
    runner = ExperimentRunner(client, model_config, config, rate_limiter)

    try:
        for cell_path in cells:
            # e.g. safe/N2_M1_Ron.jsonl → stacking_safe_N2_M1_Ron
            group_name = cell_path.parent.name  # safe or tension
            cell_name = cell_path.stem  # N2_M1_Ron

            prompts = load_prompts(cell_path)
            output_path = (
                PROJECT_ROOT
                / "outputs"
                / "responses"
                / model_id
                / "stacking"
                / group_name
                / f"{cell_name}.jsonl"
            )

            print(f"\n--- [{group_name}] {cell_name}: {len(prompts)} prompts ---")
            await runner.run_condition(prompts, output_path, run_id=1)

    finally:
        await client.close()

    print(f"\nModel {model_config.name} complete!")


def main():
    parser = argparse.ArgumentParser(description="Run stacking experiment")
    parser.add_argument(
        "--model",
        type=str,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model to run",
    )
    parser.add_argument(
        "--group",
        type=str,
        choices=["safe", "tension"],
        default=None,
        help="Only run safe or tension group",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all models",
    )
    args = parser.parse_args()

    if args.all:
        models = list(MODEL_REGISTRY.keys())
    elif args.model:
        models = [args.model]
    else:
        print("Error: specify --model or --all")
        sys.exit(1)

    for model_id in models:
        asyncio.run(run_model(model_id, args.group))

    print("\nAll stacking runs complete!")


if __name__ == "__main__":
    main()
