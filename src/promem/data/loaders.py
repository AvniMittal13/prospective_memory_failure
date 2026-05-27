"""Dataset loaders for all five benchmarks."""

from pathlib import Path
from typing import Optional

from datasets import load_dataset


def load_ifeval(cache_dir: Optional[Path] = None) -> list[dict]:
    """Load google/IFEval dataset.

    Returns list of dicts with keys:
        key, prompt, instruction_id_list, kwargs
    """
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    ds = load_dataset("google/IFEval", split="train", **kwargs)
    return [dict(row) for row in ds]


def load_gsm8k(cache_dir: Optional[Path] = None) -> list[dict]:
    """Load openai/gsm8k test split.

    Extracts gold answer number from the '####' delimiter.
    Returns list of dicts with keys:
        question, answer_raw, gold_number
    """
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    ds = load_dataset("openai/gsm8k", "main", split="test", **kwargs)
    items = []
    for row in ds:
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append({
            "question": row["question"],
            "answer_raw": row["answer"],
            "gold_number": gold,
        })
    return items


def load_mmlu(cache_dir: Optional[Path] = None) -> list[dict]:
    """Load cais/mmlu test split.

    Returns list of dicts with keys:
        question, choices (list[str]), answer_idx (int 0-3), subject
    """
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    ds = load_dataset("cais/mmlu", "all", split="test", **kwargs)
    return [
        {
            "question": row["question"],
            "choices": row["choices"],
            "answer_idx": row["answer"],
            "subject": row["subject"],
        }
        for row in ds
    ]


def load_triviaqa(cache_dir: Optional[Path] = None) -> list[dict]:
    """Load trivia_qa (rc.nocontext) validation split.

    Returns list of dicts with keys:
        question, answer_aliases (list[str])
    """
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    ds = load_dataset("trivia_qa", "rc.nocontext", split="validation", **kwargs)
    return [
        {
            "question": row["question"],
            "answer_aliases": row["answer"]["aliases"],
        }
        for row in ds
    ]


def load_cnndm(
    cache_dir: Optional[Path] = None,
    min_tokens: int = 600,
    max_tokens: int = 1000,
) -> list[dict]:
    """Load cnn_dailymail test split, filtered by article token count.

    Uses tiktoken cl100k_base for token counting (GPT-4 family reference).
    Returns list of dicts with keys:
        article, highlights, token_count
    """
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    ds = load_dataset("cnn_dailymail", "3.0.0", split="test", **kwargs)
    filtered = []
    for row in ds:
        n_tokens = len(enc.encode(row["article"]))
        if min_tokens <= n_tokens <= max_tokens:
            filtered.append({
                "article": row["article"],
                "highlights": row["highlights"],
                "token_count": n_tokens,
            })
    return filtered
