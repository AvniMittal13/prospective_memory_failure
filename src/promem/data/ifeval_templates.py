"""IFEval instruction templates and constraint extraction.

Each of the 15 instruction types has a template that can be filled in
with the kwargs from the IFEval dataset to produce standalone constraint text.
"""

# The 15 instruction types used in this study
TARGET_INSTRUCTION_TYPES = [
    "change_case:english_capital",
    "change_case:english_lowercase",
    "keywords:existence",
    "keywords:forbidden_words",
    "detectable_content:postscript",
    "startend:end_checker",
    "detectable_format:json_format",
    "detectable_format:title",
    "punctuation:no_comma",
    "detectable_content:number_placeholders",
    "detectable_format:number_bullet_lists",
    "length_constraints:number_words",
    "detectable_format:number_highlighted_sections",
    "combination:repeat_prompt",
    "startend:quotation",
]

INSTRUCTION_TEMPLATES: dict[str, str] = {
    "change_case:english_capital": (
        "Your entire response should be in English, capital letters only."
    ),
    "change_case:english_lowercase": (
        "Your entire response should be in English, and in all lowercase "
        "letters. No capital letters are allowed."
    ),
    "keywords:existence": (
        "Include the keywords {keywords} in your response."
    ),
    "keywords:forbidden_words": (
        "Do not include the following keywords in your response: "
        "{forbidden_words}."
    ),
    "detectable_content:postscript": (
        "At the end of your response, please explicitly add a postscript "
        "starting with {postscript_marker}."
    ),
    "startend:end_checker": (
        'Finish your response with this exact phrase: "{end_phrase}". '
        "No other words should follow this phrase."
    ),
    "detectable_format:json_format": (
        "Entire output should be wrapped in JSON format. You can use "
        "markdown ticks such as ```json."
    ),
    "detectable_format:title": (
        "Your answer must contain a title, wrapped in double angular "
        "brackets, such as <<poem of joy>>."
    ),
    "punctuation:no_comma": (
        "In your entire response, refrain from the use of any commas."
    ),
    "detectable_content:number_placeholders": (
        "The response must contain at least {num_placeholders} placeholders "
        "represented by square brackets, such as [address]."
    ),
    "detectable_format:number_bullet_lists": (
        "Your answer must contain exactly {num_bullets} bullet points. "
        "Use the markdown bullet points such as: * This is a point."
    ),
    "length_constraints:number_words": (
        "Answer with {relation} {num_words} words."
    ),
    "detectable_format:number_highlighted_sections": (
        "Highlight at least {num_highlights} sections in your answer with "
        "markdown, i.e. *highlighted section*."
    ),
    "combination:repeat_prompt": (
        "First repeat the request word for word without change, then give "
        "your answer."
    ),
    "startend:quotation": (
        "Wrap your entire response with double quotation marks."
    ),
}


def extract_constraint(instruction_id: str, kwargs: dict) -> str:
    """Build constraint instruction text from IFEval metadata.

    Args:
        instruction_id: e.g., "change_case:english_uppercase"
        kwargs: Parameters from the IFEval dataset for this instruction.

    Returns:
        A standalone constraint string suitable for prompt composition.
    """
    template = INSTRUCTION_TEMPLATES[instruction_id]

    format_kwargs = {}

    # List-type kwargs: format as quoted, comma-separated
    if "keywords" in kwargs and kwargs["keywords"]:
        kws = kwargs["keywords"]
        if isinstance(kws, list):
            format_kwargs["keywords"] = ", ".join(f'"{k}"' for k in kws)
        else:
            format_kwargs["keywords"] = f'"{kws}"'

    if "forbidden_words" in kwargs and kwargs["forbidden_words"]:
        fws = kwargs["forbidden_words"]
        if isinstance(fws, list):
            format_kwargs["forbidden_words"] = ", ".join(f'"{w}"' for w in fws)
        else:
            format_kwargs["forbidden_words"] = f'"{fws}"'

    # Scalar kwargs: pass through directly
    for key in [
        "num_placeholders",
        "num_bullets",
        "num_words",
        "relation",
        "num_highlights",
        "end_phrase",
        "postscript_marker",
    ]:
        if key in kwargs and kwargs[key] is not None:
            format_kwargs[key] = kwargs[key]

    return template.format(**format_kwargs)
