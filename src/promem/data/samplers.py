"""Stratified sampling for IFEval and random sampling for benchmarks."""

import random
from collections import defaultdict
from typing import Optional

from .ifeval_templates import TARGET_INSTRUCTION_TYPES


def _clean_kwargs(kwargs_dict: dict) -> dict:
    """Remove None-valued keys from kwargs dict."""
    return {k: v for k, v in kwargs_dict.items() if v is not None}


def sample_ifeval(
    ifeval_data: list[dict],
    per_type: int = 6,
    seed: int = 42,
) -> list[dict]:
    """Stratified sampling: `per_type` items per instruction type.

    Strategy:
    - For each IFEval item, check each instruction_id against our 15 types.
    - Prefer single-instruction prompts for cleaner experimental design.
    - Avoid reusing the same IFEval prompt for multiple types when possible.

    Args:
        ifeval_data: Full IFEval dataset (list of dicts).
        per_type: Number of samples per instruction type.
        seed: Random seed for reproducibility.

    Returns:
        List of sample dicts, each with:
        - ifeval_key: original prompt key
        - original_prompt: full IFEval prompt text
        - instruction_id: the target instruction type
        - instruction_kwargs: cleaned kwargs for this instruction
        - num_instructions_in_original: how many instructions in the original
    """
    rng = random.Random(seed)

    # Build candidate pool per type
    candidates_by_type: dict[str, list[dict]] = defaultdict(list)

    for item in ifeval_data:
        inst_ids = item.get("instruction_id_list", [])
        raw_kwargs = item.get("kwargs", [])

        for idx, inst_id in enumerate(inst_ids):
            if inst_id in TARGET_INSTRUCTION_TYPES:
                kw = raw_kwargs[idx] if idx < len(raw_kwargs) else {}
                candidate = {
                    "ifeval_key": item.get("key", item.get("prompt", "")[:60]),
                    "original_prompt": item["prompt"],
                    "instruction_id": inst_id,
                    "instruction_kwargs": _clean_kwargs(kw),
                    "num_instructions_in_original": len(inst_ids),
                }
                candidates_by_type[inst_id].append(candidate)

    # Sample per type: prefer single-instruction prompts, avoid reuse
    samples = []
    used_keys = set()

    for inst_type in TARGET_INSTRUCTION_TYPES:
        pool = candidates_by_type[inst_type]
        preferred = [c for c in pool if c["num_instructions_in_original"] == 1]
        fallback = [c for c in pool if c["num_instructions_in_original"] > 1]
        rng.shuffle(preferred)
        rng.shuffle(fallback)

        selected = []
        for c in preferred + fallback:
            if len(selected) >= per_type:
                break
            if c["ifeval_key"] not in used_keys:
                selected.append(c)
                used_keys.add(c["ifeval_key"])

        # If still short, allow key reuse across types
        if len(selected) < per_type:
            for c in preferred + fallback:
                if len(selected) >= per_type:
                    break
                if c not in selected:
                    selected.append(c)

        if len(selected) < per_type:
            raise ValueError(
                f"Only found {len(selected)} candidates for {inst_type}, "
                f"need {per_type}"
            )

        samples.extend(selected)

    return samples


def sample_benchmark(
    data: list[dict],
    n: int,
    seed: int = 42,
) -> list[dict]:
    """Random sample of n items from a benchmark dataset.

    Args:
        data: Full benchmark dataset.
        n: Number of items to sample.
        seed: Random seed.

    Returns:
        List of n sampled items.
    """
    rng = random.Random(seed)
    if len(data) < n:
        raise ValueError(f"Dataset has {len(data)} items, need {n}")
    return rng.sample(data, n)


def sample_mmlu_balanced(
    mmlu_data: list[dict],
    n: int = 90,
    seed: int = 42,
) -> list[dict]:
    """Sample MMLU items balanced across broad subject categories.

    Groups subjects into STEM, humanities, social science, and other,
    then samples proportionally.

    Args:
        mmlu_data: Full MMLU dataset.
        n: Total number of items to sample.
        seed: Random seed.

    Returns:
        List of n sampled items.
    """
    rng = random.Random(seed)

    # Broad subject categories
    stem_subjects = {
        "abstract_algebra", "anatomy", "astronomy", "college_biology",
        "college_chemistry", "college_computer_science", "college_mathematics",
        "college_physics", "computer_security", "conceptual_physics",
        "electrical_engineering", "elementary_mathematics",
        "high_school_biology", "high_school_chemistry",
        "high_school_computer_science", "high_school_mathematics",
        "high_school_physics", "high_school_statistics",
        "machine_learning", "medical_genetics", "virology",
    }
    humanities_subjects = {
        "formal_logic", "high_school_european_history",
        "high_school_us_history", "high_school_world_history",
        "international_law", "jurisprudence", "logical_fallacies",
        "moral_disputes", "moral_scenarios", "philosophy",
        "prehistory", "professional_law", "world_religions",
    }
    social_subjects = {
        "econometrics", "high_school_geography",
        "high_school_government_and_politics", "high_school_macroeconomics",
        "high_school_microeconomics", "high_school_psychology",
        "human_sexuality", "professional_psychology", "public_relations",
        "security_studies", "sociology", "us_foreign_policy",
    }

    def categorize(subject: str) -> str:
        s = subject.replace(" ", "_").lower()
        if s in stem_subjects:
            return "stem"
        if s in humanities_subjects:
            return "humanities"
        if s in social_subjects:
            return "social"
        return "other"

    # Group by category
    by_category: dict[str, list[dict]] = defaultdict(list)
    for item in mmlu_data:
        cat = categorize(item["subject"])
        by_category[cat].append(item)

    # Sample proportionally (roughly equal across categories)
    categories = sorted(by_category.keys())
    per_cat = n // len(categories)
    remainder = n % len(categories)

    samples = []
    for i, cat in enumerate(categories):
        count = per_cat + (1 if i < remainder else 0)
        pool = by_category[cat]
        rng.shuffle(pool)
        samples.extend(pool[:count])

    rng.shuffle(samples)
    return samples[:n]


def sample_gsm8k_chains(
    gsm8k_data: list[dict],
    n_singles: int = 90,
    n_triplets: int = 30,
    n_quintuplets: int = 18,
    seed: int = 42,
) -> dict[str, list]:
    """Sample GSM8K items for singles, triplets, and quintuplets.

    Ensures no overlap between singles and chain items.

    Returns:
        Dict with keys "singles", "triplets", "quintuplets".
        - singles: list of 90 dicts
        - triplets: list of 30 lists, each containing 3 dicts
        - quintuplets: list of 18 lists, each containing 5 dicts
    """
    rng = random.Random(seed)
    shuffled = gsm8k_data.copy()
    rng.shuffle(shuffled)

    idx = 0
    singles = shuffled[idx : idx + n_singles]
    idx += n_singles

    triplets = []
    for _ in range(n_triplets):
        triplets.append(shuffled[idx : idx + 3])
        idx += 3

    quintuplets = []
    for _ in range(n_quintuplets):
        quintuplets.append(shuffled[idx : idx + 5])
        idx += 5

    if idx > len(shuffled):
        raise ValueError(
            f"Not enough GSM8K items: need {idx}, have {len(shuffled)}"
        )

    return {
        "singles": singles,
        "triplets": triplets,
        "quintuplets": quintuplets,
    }
