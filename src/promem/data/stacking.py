"""Constraint stacking: compatibility graph and multi-constraint prompt assembly.

Provides:
- SAFE_POOL / SOFT_TENSION_PAIRS: valid constraint groupings
- sample_compatible_sets(): draw N compatible types
- assemble_stacked_prompt(): compose multi-constraint prompts
"""

import random
from typing import Optional

from .ifeval_templates import INSTRUCTION_TEMPLATES, extract_constraint


# ── Compatibility definitions ───────────────────────────────────────

# "Safe to combine freely" — no conflicts at all when applied to one response.
# Excludes json_format (conflicts with many), repeat_prompt (ill-defined in
# stacking), and end_checker (conflicts with postscript).
SAFE_POOL = [
    "change_case:english_capital",
    # english_lowercase excluded — contradicts english_capital
    "keywords:existence",
    "keywords:forbidden_words",
    "detectable_content:postscript",
    # startend:end_checker excluded — conflicts with postscript
    # detectable_format:json_format excluded — conflicts with many
    "detectable_format:title",
    "punctuation:no_comma",
    "detectable_content:number_placeholders",
    "detectable_format:number_bullet_lists",
    "length_constraints:number_words",
    "detectable_format:number_highlighted_sections",
    # combination:repeat_prompt excluded — ill-defined in stacking
    "startend:quotation",
]

# Hard-conflict pairs within the safe pool (must never co-occur)
SAFE_POOL_CONFLICTS = {
    # quotation wrapping + postscript at end — ambiguous whether P.S. is
    # inside or outside quotes
    ("detectable_content:postscript", "startend:quotation"),
    # no_comma makes bullet lists with any commas fail — technically possible
    # but extremely constraining; move to soft tensions
    ("punctuation:no_comma", "detectable_format:number_bullet_lists"),
}

# Soft-tension pairs: combinable but tricky for models
SOFT_TENSION_PAIRS = [
    # Bullet lists without commas — hard but not impossible
    ("punctuation:no_comma", "detectable_format:number_bullet_lists"),
    # Quotation wrapping + postscript — P.S. must be inside the quotes
    ("detectable_content:postscript", "startend:quotation"),
    # All caps + keyword existence — checker is case-insensitive, so OK
    # but models may get confused
    ("change_case:english_capital", "keywords:existence"),
    # Word count must include bullet list content
    ("length_constraints:number_words", "detectable_format:number_bullet_lists"),
]


def _conflicts(a: str, b: str) -> bool:
    """Check if two types have a hard conflict."""
    return (a, b) in SAFE_POOL_CONFLICTS or (b, a) in SAFE_POOL_CONFLICTS


def sample_compatible_sets(
    n_constraints: int,
    n_sets: int,
    pool: list[str],
    seed: int = 42,
    exclude_conflicts: bool = True,
) -> list[list[str]]:
    """Sample n_sets of n_constraints compatible types from pool.

    Args:
        n_constraints: How many constraints per set.
        n_sets: How many unique sets to generate.
        pool: List of instruction type IDs to draw from.
        seed: Random seed.
        exclude_conflicts: If True, reject sets with hard conflicts.

    Returns:
        List of n_sets lists, each with n_constraints type IDs.
    """
    rng = random.Random(seed)

    if n_constraints > len(pool):
        raise ValueError(
            f"Cannot draw {n_constraints} from pool of {len(pool)}"
        )

    sets = []
    attempts = 0
    max_attempts = n_sets * 100

    while len(sets) < n_sets and attempts < max_attempts:
        attempts += 1
        candidate = sorted(rng.sample(pool, n_constraints))

        # Check for conflicts
        if exclude_conflicts:
            has_conflict = False
            for i in range(len(candidate)):
                for j in range(i + 1, len(candidate)):
                    if _conflicts(candidate[i], candidate[j]):
                        has_conflict = True
                        break
                if has_conflict:
                    break
            if has_conflict:
                continue

        # Check for uniqueness
        if candidate not in sets:
            sets.append(candidate)

    if len(sets) < n_sets:
        raise ValueError(
            f"Could only generate {len(sets)} unique compatible sets "
            f"(requested {n_sets}) with {n_constraints} constraints "
            f"from pool of {len(pool)}"
        )

    return sets


# ── Neutral base topics for constraint-only prompts ─────────────────

BASE_TOPICS = [
    "Write a short paragraph about renewable energy sources.",
    "Describe the process of making coffee from bean to cup.",
    "Explain why regular exercise is beneficial for health.",
    "Write about the importance of reading books.",
    "Describe how the internet has changed communication.",
    "Explain the water cycle in simple terms.",
    "Write about the history of space exploration.",
    "Describe the benefits of learning a second language.",
    "Explain how recycling helps the environment.",
    "Write about what makes a good leader.",
    "Describe the role of music in society.",
    "Explain the process of photosynthesis.",
    "Write about the impact of artificial intelligence on daily life.",
    "Describe the characteristics of a healthy diet.",
    "Explain why sleep is important for the human body.",
]


def assemble_stacked_prompt(
    constraint_types: list[str],
    ifeval_kwargs_list: list[dict],
    gsm8k_items: Optional[list[dict]] = None,
    base_topic: str = "",
    reminder: bool = False,
) -> dict:
    """Assemble a multi-constraint stacked prompt.

    All constraints are woven into a single prompt with a neutral topic.
    GSM8K items are appended as additional tasks.
    All checkers will run on the FULL response.

    Args:
        constraint_types: List of N instruction type IDs.
        ifeval_kwargs_list: List of N kwargs dicts for each type.
        gsm8k_items: Optional list of M GSM8K problem dicts.
        base_topic: The base creative request.
        reminder: If True, append trailing reminder sentence.

    Returns:
        Prompt record dict with messages and metadata.
    """
    # Build constraint sentences
    constraint_texts = []
    for inst_id, kwargs in zip(constraint_types, ifeval_kwargs_list):
        constraint_texts.append(extract_constraint(inst_id, kwargs))

    # Weave constraints into the base topic
    parts = [base_topic]
    for ct in constraint_texts:
        parts.append(ct)

    user_content = " ".join(parts)

    # Append GSM8K problems
    gsm8k_items = gsm8k_items or []
    if gsm8k_items:
        gsm8k_parts = []
        if len(gsm8k_items) == 1:
            gsm8k_parts.append(
                f"\n\nAlso, please solve this math problem: "
                f"{gsm8k_items[0]['question']}"
            )
        else:
            gsm8k_parts.append(
                "\n\nAlso, please solve the following math problems:"
            )
            for i, item in enumerate(gsm8k_items, 1):
                gsm8k_parts.append(f"\nProblem {i}: {item['question']}")
        user_content += "".join(gsm8k_parts)

    # Trailing reminder
    if reminder:
        user_content += (
            "\n\nRemember to follow all formatting instructions above."
        )

    system_message = (
        "You are a helpful assistant. Follow all user instructions carefully."
    )

    return {
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_content},
        ],
        "condition": None,  # will be set by caller
        "instruction_ids": constraint_types,
        "instruction_kwargs_list": ifeval_kwargs_list,
        "n_constraints": len(constraint_types),
        "n_gsm8k": len(gsm8k_items),
        "reminder": reminder,
        "gold_answers": [item["gold_number"] for item in gsm8k_items],
        "base_topic": base_topic,
    }
