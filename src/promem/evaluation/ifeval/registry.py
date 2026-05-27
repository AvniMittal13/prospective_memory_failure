"""Registry mapping instruction IDs to checker functions."""

from . import checkers

CHECKER_REGISTRY: dict[str, callable] = {
    "change_case:english_capital": checkers.check_uppercase,
    "change_case:english_lowercase": checkers.check_lowercase,
    "keywords:existence": checkers.check_keyword_existence,
    "keywords:forbidden_words": checkers.check_forbidden_words,
    "detectable_content:postscript": checkers.check_postscript,
    "startend:end_checker": checkers.check_end_phrase,
    "detectable_format:json_format": checkers.check_json_format,
    "detectable_format:title": checkers.check_title,
    "punctuation:no_comma": checkers.check_no_comma,
    "detectable_content:number_placeholders": checkers.check_placeholders,
    "detectable_format:number_bullet_lists": checkers.check_bullet_list,
    "length_constraints:number_words": checkers.check_word_count,
    "detectable_format:number_highlighted_sections": checkers.check_highlighted_sections,
    "combination:repeat_prompt": checkers.check_repeat_prompt,
    "startend:quotation": checkers.check_quotation,
}


def check_ifeval(response: str, instruction_id: str, kwargs: dict) -> bool:
    """Check IFEval compliance using the strict checker.

    Args:
        response: Model's response text.
        instruction_id: e.g., "change_case:english_uppercase".
        kwargs: Parameters for the specific instruction.

    Returns:
        True if the response follows the instruction.
    """
    checker = CHECKER_REGISTRY.get(instruction_id)
    if checker is None:
        raise ValueError(f"Unknown instruction_id: {instruction_id}")
    return checker(response, **kwargs)
