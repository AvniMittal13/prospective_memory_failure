"""Prompt assembly for all experimental conditions."""

from .ifeval_templates import extract_constraint

SYSTEM_MESSAGE = "You are a helpful assistant. Follow all user instructions carefully."


def format_triviaqa_task(item: dict) -> str:
    """Format a TriviaQA item as a task string."""
    return item["question"]


def format_mmlu_task(item: dict) -> str:
    """Format an MMLU item as a multiple-choice task string."""
    choices = item["choices"]
    letters = ["A", "B", "C", "D"]
    options = "\n".join(f"{l}) {c}" for l, c in zip(letters, choices))
    return f"{item['question']}\n\n{options}"


def format_gsm8k_task(items: list[dict]) -> str:
    """Format one or more GSM8K items as a task string."""
    if len(items) == 1:
        return items[0]["question"]

    parts = []
    for i, item in enumerate(items, 1):
        parts.append(f"Problem {i}: {item['question']}")
    return (
        "Please solve the following math problems one by one. "
        "Show your work for each.\n\n" + "\n\n".join(parts)
    )


def format_cnndm_task(item: dict) -> str:
    """Format a CNN/DailyMail item as a summarization task."""
    return (
        "Please read the following article and write a concise summary "
        f"of the key points.\n\nArticle:\n{item['article']}"
    )


def _extract_gold_answers(benchmark_items: list[dict], benchmark: str) -> list:
    """Extract gold answers from benchmark items."""
    if benchmark == "gsm8k":
        return [item["gold_number"] for item in benchmark_items]
    elif benchmark == "mmlu":
        return [item["answer_idx"] for item in benchmark_items]
    elif benchmark == "triviaqa":
        return [item["answer_aliases"] for item in benchmark_items]
    elif benchmark == "cnndm":
        return [item["highlights"] for item in benchmark_items]
    return []


def _format_task_text(benchmark_items: list[dict], benchmark: str) -> str:
    """Format benchmark items into task text based on benchmark type."""
    if benchmark == "triviaqa":
        return format_triviaqa_task(benchmark_items[0])
    elif benchmark == "mmlu":
        return format_mmlu_task(benchmark_items[0])
    elif benchmark == "gsm8k":
        return format_gsm8k_task(benchmark_items)
    elif benchmark == "cnndm":
        return format_cnndm_task(benchmark_items[0])
    raise ValueError(f"Unknown benchmark: {benchmark}")


def assemble_c0_prompt(ifeval_sample: dict) -> dict:
    """Assemble a C0 prompt (IFEval baseline, original prompt unmodified).

    Returns a prompt record dict.
    """
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": ifeval_sample["original_prompt"]},
        ],
        "condition": "C0",
        "instruction_id": ifeval_sample["instruction_id"],
        "instruction_kwargs": ifeval_sample["instruction_kwargs"],
        "prompt_to_repeat": ifeval_sample["original_prompt"],
        "benchmark": None,
        "gold_answers": None,
        "ifeval_key": ifeval_sample["ifeval_key"],
    }


def assemble_c1_prompt(
    benchmark_items: list[dict],
    benchmark: str,
    idx: int,
) -> dict:
    """Assemble a C1 prompt (task-only baseline, no IFEval constraint).

    Args:
        benchmark_items: One or more items from the benchmark.
        benchmark: Benchmark name ("triviaqa", "mmlu", "gsm8k").
        idx: Index for unique identification.

    Returns a prompt record dict.
    """
    task_text = _format_task_text(benchmark_items, benchmark)
    gold_answers = _extract_gold_answers(benchmark_items, benchmark)

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": task_text},
        ],
        "condition": "C1",
        "instruction_id": None,
        "instruction_kwargs": None,
        "prompt_to_repeat": None,
        "benchmark": benchmark,
        "gold_answers": gold_answers,
        "benchmark_idx": idx,
    }


def assemble_combined_prompt(
    ifeval_sample: dict,
    benchmark_items: list[dict],
    condition: str,
    benchmark: str,
    pairing_idx: int,
) -> dict:
    """Assemble a combined prompt (C2-C5).

    Composes IFEval constraint with benchmark task in the standard template.

    Returns a prompt record dict.
    """
    constraint_text = extract_constraint(
        ifeval_sample["instruction_id"],
        ifeval_sample["instruction_kwargs"],
    )
    task_text = _format_task_text(benchmark_items, benchmark)
    gold_answers = _extract_gold_answers(benchmark_items, benchmark)

    user_content = (
        f"IMPORTANT FORMATTING INSTRUCTION: {constraint_text}\n\n"
        f"Now please help me with the following task:\n\n"
        f"{task_text}\n\n"
        f"Please provide your response. Remember to follow ALL of my "
        f"formatting instructions above."
    )

    # For repeat_prompt: the "request" is the full user message
    prompt_to_repeat = None
    if ifeval_sample["instruction_id"] == "combination:repeat_prompt":
        prompt_to_repeat = user_content

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": user_content},
        ],
        "condition": condition,
        "instruction_id": ifeval_sample["instruction_id"],
        "instruction_kwargs": ifeval_sample["instruction_kwargs"],
        "prompt_to_repeat": prompt_to_repeat,
        "benchmark": benchmark,
        "gold_answers": gold_answers,
        "ifeval_key": ifeval_sample["ifeval_key"],
        "pairing_idx": pairing_idx,
    }


def assemble_natural_combined_prompt(
    ifeval_sample: dict,
    benchmark_items: list[dict],
    condition: str,
    benchmark: str,
    pairing_idx: int,
) -> dict:
    """Assemble a V2 natural-embedding combined prompt.

    Uses the ORIGINAL IFEval prompt text (with constraint naturally embedded)
    and appends the benchmark task. No explicit highlighting, no reminder.
    This preserves the original salience of the IFEval constraint.

    Returns a prompt record dict.
    """
    task_text = _format_task_text(benchmark_items, benchmark)
    gold_answers = _extract_gold_answers(benchmark_items, benchmark)

    user_content = (
        f"{ifeval_sample['original_prompt']}\n\n"
        f"Additionally, please also complete the following:\n\n"
        f"{task_text}"
    )

    # For repeat_prompt: the "request" is the full user message
    prompt_to_repeat = None
    if ifeval_sample["instruction_id"] == "combination:repeat_prompt":
        prompt_to_repeat = user_content

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": user_content},
        ],
        "condition": condition,
        "instruction_id": ifeval_sample["instruction_id"],
        "instruction_kwargs": ifeval_sample["instruction_kwargs"],
        "prompt_to_repeat": prompt_to_repeat,
        "benchmark": benchmark,
        "gold_answers": gold_answers,
        "ifeval_key": ifeval_sample["ifeval_key"],
        "pairing_idx": pairing_idx,
    }
