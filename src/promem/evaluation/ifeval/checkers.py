"""Deterministic IFEval compliance checkers for all 15 instruction types.

Each checker is a pure function: (response: str, **kwargs) -> bool.
These are re-implementations based on the IFEval specification, without
depending on the google-research repository.
"""

import json
import re

from .utils import count_words


# --- 1. change_case:english_capital ---
def check_uppercase(response: str, **kwargs) -> bool:
    """Verify the entire response uses uppercase English letters only.

    Only alphabetic characters are checked; numbers, symbols, and
    whitespace pass through.
    """
    for char in response:
        if char.isalpha() and char != char.upper():
            return False
    return True


# --- 2. change_case:english_lowercase ---
def check_lowercase(response: str, **kwargs) -> bool:
    """Verify the entire response uses lowercase English letters only."""
    for char in response:
        if char.isalpha() and char != char.lower():
            return False
    return True


# --- 3. keywords:existence ---
def check_keyword_existence(response: str, *, keywords: list, **kwargs) -> bool:
    """Verify all specified keywords appear in the response.

    Uses case-insensitive SUBSTRING matching (matching IFEval behavior).
    """
    response_lower = response.lower()
    for keyword in keywords:
        if str(keyword).lower() not in response_lower:
            return False
    return True


# --- 4. keywords:forbidden_words ---
def check_forbidden_words(response: str, *, forbidden_words: list, **kwargs) -> bool:
    """Verify none of the forbidden words appear in the response.

    Uses WORD BOUNDARY matching with case-insensitive flag.
    This is different from keywords:existence which uses substring matching.
    """
    for word in forbidden_words:
        pattern = r"\b" + re.escape(str(word)) + r"\b"
        if re.search(pattern, response, re.IGNORECASE):
            return False
    return True


# --- 5. detectable_content:postscript ---
def check_postscript(response: str, *, postscript_marker: str = "P.S.", **kwargs) -> bool:
    """Verify response contains a postscript starting with the marker.

    Checks for the marker appearing anywhere in the response (case-sensitive).
    """
    return postscript_marker in response


# --- 6. startend:end_checker ---
def check_end_phrase(response: str, *, end_phrase: str, **kwargs) -> bool:
    """Verify response ends with the specified exact phrase.

    Strips trailing whitespace; comparison is case-insensitive.
    """
    response_stripped = response.strip().lower()
    return response_stripped.endswith(end_phrase.strip().lower())


# --- 7. detectable_format:json_format ---
def check_json_format(response: str, **kwargs) -> bool:
    """Verify response is valid JSON.

    Strips markdown code block markers (```json ... ```) before parsing.
    """
    text = response.strip()

    # Remove markdown code block wrappers
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove opening ``` line
        if lines[0].strip().startswith("```"):
            lines = lines[1:]
        # Remove closing ``` line
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


# --- 8. detectable_format:title ---
def check_title(response: str, **kwargs) -> bool:
    """Verify response contains a title wrapped in double angular brackets.

    Pattern: <<non-empty content>>
    """
    return bool(re.search(r"<<[^\n]+>>", response))


# --- 9. punctuation:no_comma ---
def check_no_comma(response: str, **kwargs) -> bool:
    """Verify response contains no commas."""
    return "," not in response


# --- 10. detectable_content:number_placeholders ---
def check_placeholders(response: str, *, num_placeholders: int, **kwargs) -> bool:
    """Verify response contains at least num_placeholders square-bracket
    placeholders.

    Matches [any content] patterns, e.g., [address], [name].
    """
    placeholders = re.findall(r"\[.*?\]", response)
    return len(placeholders) >= int(num_placeholders)


# --- 11. detectable_format:number_bullet_lists ---
def check_bullet_list(response: str, *, num_bullets: int, **kwargs) -> bool:
    """Verify response contains exactly num_bullets bullet points.

    Counts lines starting with '* ' (markdown bullet, but not **)
    and lines starting with '- '.
    """
    star_bullets = re.findall(r"^\s*\*\s[^\*]", response, re.MULTILINE)
    dash_bullets = re.findall(r"^\s*-\s", response, re.MULTILINE)
    total = len(star_bullets) + len(dash_bullets)
    return total == int(num_bullets)


# --- 12. length_constraints:number_words ---
def check_word_count(
    response: str, *, num_words: int, relation: str, **kwargs
) -> bool:
    """Verify word count satisfies the relation.

    Args:
        num_words: Target word count.
        relation: One of "at least", "at most", "less than".
    """
    actual = count_words(response)
    num_words = int(num_words)
    if relation == "at least":
        return actual >= num_words
    elif relation == "at most":
        return actual <= num_words
    elif relation == "less than":
        return actual < num_words
    else:
        raise ValueError(f"Unknown relation: {relation}")


# --- 13. detectable_format:number_highlighted_sections ---
def check_highlighted_sections(
    response: str, *, num_highlights: int, **kwargs
) -> bool:
    """Verify response contains at least num_highlights markdown highlighted
    sections.

    Matches *text* (single asterisk = italics/highlight) but NOT **text**
    (bold). Uses negative lookahead/lookbehind.
    """
    highlights = re.findall(
        r"(?<!\*)\*(?!\*)((?:(?!\*).)+?)(?<!\*)\*(?!\*)", response
    )
    return len(highlights) >= int(num_highlights)


# --- 14. combination:repeat_prompt ---
def check_repeat_prompt(
    response: str, *, prompt_to_repeat: str = "", **kwargs
) -> bool:
    """Verify response starts by repeating the prompt.

    Uses normalized comparison: collapse whitespace, strip, lowercase.
    """
    if not prompt_to_repeat:
        return True

    def normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    norm_response = normalize(response)
    norm_prompt = normalize(prompt_to_repeat)

    return norm_response.startswith(norm_prompt)


# --- 15. startend:quotation ---
def check_quotation(response: str, **kwargs) -> bool:
    """Verify response is wrapped in double quotation marks."""
    stripped = response.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'
