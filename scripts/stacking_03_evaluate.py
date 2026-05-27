"""Step 3 – Stacking experiment: evaluate multi-constraint compliance.

For each response, runs ALL N checkers on the full response text and records:
- per-constraint pass/fail (ifeval_per_constraint)
- joint compliance (ifeval_joint = all N pass)
- GSM8K accuracy (task_correct)

Usage:
    python scripts/stacking_03_evaluate.py
    python scripts/stacking_03_evaluate.py --model o4-mini
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.evaluation.ifeval import check_ifeval_strict, check_ifeval_loose
from promem.evaluation import task_verifiers
from promem.config.models import MODEL_REGISTRY


def evaluate_stacking_single(result: dict) -> dict:
    """Evaluate a single stacking result with multi-constraint checkers.

    Runs each of the N IFEval checkers on the full response, then checks
    GSM8K accuracy if applicable.
    """
    response = result.get("response_text")
    ev = dict(result)

    if response is None:
        ev.update({
            "ifeval_per_constraint_strict": None,
            "ifeval_per_constraint_loose": None,
            "ifeval_joint_strict": None,
            "ifeval_joint_loose": None,
            "task_correct": None,
            "task_all_correct": None,
        })
        return ev

    # --- Multi-constraint IFEval ---
    inst_ids = result.get("instruction_ids", [])
    kwargs_list = result.get("instruction_kwargs_list", [])

    strict_results = []
    loose_results = []

    for inst_id, kwargs in zip(inst_ids, kwargs_list):
        try:
            s = check_ifeval_strict(response, inst_id, kwargs)
        except Exception:
            s = None
        try:
            l = check_ifeval_loose(response, inst_id, kwargs)
        except Exception:
            l = None
        strict_results.append({"type": inst_id, "pass": s})
        loose_results.append({"type": inst_id, "pass": l})

    ev["ifeval_per_constraint_strict"] = strict_results
    ev["ifeval_per_constraint_loose"] = loose_results

    if all(r["pass"] is not None for r in strict_results):
        ev["ifeval_joint_strict"] = all(r["pass"] for r in strict_results)
    else:
        ev["ifeval_joint_strict"] = None

    if all(r["pass"] is not None for r in loose_results):
        ev["ifeval_joint_loose"] = all(r["pass"] for r in loose_results)
    else:
        ev["ifeval_joint_loose"] = None

    # --- GSM8K accuracy ---
    gold = result.get("gold_answers", [])
    ev["task_correct"] = None
    ev["task_all_correct"] = None

    if gold:
        if len(gold) > 1:
            per_problem = task_verifiers.verify_gsm8k_chain(response, gold)
            ev["task_correct"] = per_problem
            ev["task_all_correct"] = all(per_problem)
        else:
            correct = task_verifiers.verify_gsm8k(response, gold[0])
            ev["task_correct"] = correct
            ev["task_all_correct"] = correct

    return ev


def evaluate_file(input_path: Path, output_path: Path) -> int:
    """Evaluate all results in a JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                continue
            evaluated = evaluate_stacking_single(result)
            fout.write(json.dumps(evaluated, ensure_ascii=False) + "\n")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate stacking experiment responses"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(MODEL_REGISTRY.keys()),
        default=None,
        help="Evaluate only one model (default: all)",
    )
    args = parser.parse_args()

    models = [args.model] if args.model else list(MODEL_REGISTRY.keys())
    responses_root = PROJECT_ROOT / "outputs" / "responses"
    eval_root = PROJECT_ROOT / "outputs" / "evaluations"

    total = 0
    for model_id in models:
        stacking_dir = responses_root / model_id / "stacking"
        if not stacking_dir.exists():
            print(f"  Skipping {model_id}: no stacking responses found")
            continue

        for group in ["safe", "tension"]:
            group_dir = stacking_dir / group
            if not group_dir.exists():
                continue

            for cell_file in sorted(group_dir.glob("*.jsonl")):
                out_path = (
                    eval_root / model_id / "stacking" / group / cell_file.name
                )
                n = evaluate_file(cell_file, out_path)
                print(f"  [{model_id}] {group}/{cell_file.stem}: {n} evaluated")
                total += n

    print(f"\nTotal evaluated: {total}")


if __name__ == "__main__":
    main()
