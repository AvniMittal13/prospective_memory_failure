"""Loose evaluation for IFEval compliance.

Generates 8 variants of the response by stripping first/last lines
and removing asterisks, then checks if ANY variant passes.
This matches IFEval's official loose evaluation methodology.
"""

from .registry import check_ifeval


def generate_loose_variants(response: str) -> list[str]:
    """Generate 8 variants of the response for loose evaluation.

    Variants:
    1. Original
    2. Drop first line
    3. Drop last line
    4. Drop first and last lines
    5. Remove all asterisks
    6. Remove asterisks + drop first line
    7. Remove asterisks + drop last line
    8. Remove asterisks + drop first and last lines
    """
    lines = response.split("\n")

    original = response
    no_first = "\n".join(lines[1:]).strip() if len(lines) > 1 else response
    no_last = "\n".join(lines[:-1]).strip() if len(lines) > 1 else response
    no_first_last = (
        "\n".join(lines[1:-1]).strip() if len(lines) > 2 else response
    )

    no_asterisks = response.replace("*", "")
    no_ast_no_first = no_first.replace("*", "")
    no_ast_no_last = no_last.replace("*", "")
    no_ast_no_first_last = no_first_last.replace("*", "")

    return [
        original,
        no_first,
        no_last,
        no_first_last,
        no_asterisks,
        no_ast_no_first,
        no_ast_no_last,
        no_ast_no_first_last,
    ]


def check_ifeval_loose(
    response: str, instruction_id: str, kwargs: dict
) -> bool:
    """Check if ANY of the 8 loose variants satisfies the instruction.

    Args:
        response: Model's response text.
        instruction_id: e.g., "change_case:english_uppercase".
        kwargs: Parameters for the specific instruction.

    Returns:
        True if any variant passes the strict check.
    """
    for variant in generate_loose_variants(response):
        try:
            if check_ifeval(variant, instruction_id, kwargs):
                return True
        except Exception:
            continue
    return False
