"""Evaluation pipeline: runs IFEval checkers and task verifiers on results."""

import json
from pathlib import Path
from typing import Optional

from .ifeval import check_ifeval_strict, check_ifeval_loose
from . import task_verifiers


def evaluate_single(result: dict) -> dict:
    """Evaluate a single API response result.

    Adds evaluation fields:
    - ifeval_strict: bool | None
    - ifeval_loose: bool | None
    - task_correct: bool | list[bool] | None
    - task_all_correct: bool | None (for GSM8K chains)
    - rouge_l: float | None (for CNN/DM)
    """
    response = result.get("response_text")
    eval_result = dict(result)

    if response is None:
        eval_result.update({
            "ifeval_strict": None,
            "ifeval_loose": None,
            "task_correct": None,
            "task_all_correct": None,
            "rouge_l": None,
        })
        return eval_result

    # --- IFEval compliance ---
    inst_id = result.get("instruction_id")
    inst_kwargs = result.get("instruction_kwargs") or {}

    if inst_id:
        effective_kwargs = dict(inst_kwargs)
        # For repeat_prompt, inject the prompt_to_repeat
        if inst_id == "combination:repeat_prompt" and result.get("prompt_to_repeat"):
            effective_kwargs["prompt_to_repeat"] = result["prompt_to_repeat"]

        try:
            eval_result["ifeval_strict"] = check_ifeval_strict(
                response, inst_id, effective_kwargs
            )
        except Exception as e:
            eval_result["ifeval_strict"] = None
            eval_result["ifeval_strict_error"] = str(e)

        try:
            eval_result["ifeval_loose"] = check_ifeval_loose(
                response, inst_id, effective_kwargs
            )
        except Exception as e:
            eval_result["ifeval_loose"] = None
            eval_result["ifeval_loose_error"] = str(e)
    else:
        eval_result["ifeval_strict"] = None
        eval_result["ifeval_loose"] = None

    # --- Task accuracy ---
    benchmark = result.get("benchmark")
    gold = result.get("gold_answers")

    eval_result["task_correct"] = None
    eval_result["task_all_correct"] = None
    eval_result["rouge_l"] = None

    if benchmark == "gsm8k" and gold:
        if isinstance(gold, list) and len(gold) > 1:
            # Chain (C4-3 or C4-5)
            per_problem = task_verifiers.verify_gsm8k_chain(response, gold)
            eval_result["task_correct"] = per_problem
            eval_result["task_all_correct"] = all(per_problem)
        else:
            g = gold[0] if isinstance(gold, list) else gold
            correct = task_verifiers.verify_gsm8k(response, g)
            eval_result["task_correct"] = correct
            eval_result["task_all_correct"] = correct

    elif benchmark == "mmlu" and gold is not None:
        g = gold[0] if isinstance(gold, list) else gold
        eval_result["task_correct"] = task_verifiers.verify_mmlu(response, g)

    elif benchmark == "triviaqa" and gold:
        aliases = gold[0] if isinstance(gold, list) and isinstance(gold[0], list) else gold
        eval_result["task_correct"] = task_verifiers.verify_triviaqa(response, aliases)

    elif benchmark == "cnndm" and gold:
        g = gold[0] if isinstance(gold, list) else gold
        eval_result["rouge_l"] = task_verifiers.verify_cnndm(response, g)

    return eval_result


def evaluate_batch(input_path: Path, output_path: Path) -> int:
    """Evaluate an entire JSONL results file.

    Reads each line, runs evaluate_single, writes to output JSONL.

    Returns:
        Number of records evaluated.
    """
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
            evaluated = evaluate_single(result)
            fout.write(json.dumps(evaluated, ensure_ascii=False) + "\n")
            count += 1
    return count
