"""Tests for all 15 IFEval checkers.

Each checker gets at least 3 test cases: pass, fail, and edge case.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promem.evaluation.ifeval.checkers import (
    check_uppercase,
    check_lowercase,
    check_keyword_existence,
    check_forbidden_words,
    check_postscript,
    check_end_phrase,
    check_json_format,
    check_title,
    check_no_comma,
    check_placeholders,
    check_bullet_list,
    check_word_count,
    check_highlighted_sections,
    check_repeat_prompt,
    check_quotation,
)


# --- 1. check_uppercase ---
class TestCheckUppercase:
    def test_pass(self):
        assert check_uppercase("HELLO WORLD 123") is True

    def test_fail(self):
        assert check_uppercase("Hello World") is False

    def test_empty(self):
        assert check_uppercase("") is True

    def test_numbers_only(self):
        assert check_uppercase("12345") is True

    def test_mixed_with_symbols(self):
        assert check_uppercase("HELLO! @#$ WORLD.") is True


# --- 2. check_lowercase ---
class TestCheckLowercase:
    def test_pass(self):
        assert check_lowercase("hello world 123") is True

    def test_fail(self):
        assert check_lowercase("Hello world") is False

    def test_empty(self):
        assert check_lowercase("") is True


# --- 3. check_keyword_existence ---
class TestCheckKeywordExistence:
    def test_pass(self):
        assert check_keyword_existence(
            "The crystalline structure is beautiful",
            keywords=["crystalline"]
        ) is True

    def test_fail(self):
        assert check_keyword_existence(
            "The structure is beautiful",
            keywords=["crystalline"]
        ) is False

    def test_case_insensitive(self):
        assert check_keyword_existence(
            "CRYSTALLINE structure",
            keywords=["crystalline"]
        ) is True

    def test_multiple_keywords(self):
        assert check_keyword_existence(
            "The crystalline and opaque structure",
            keywords=["crystalline", "opaque"]
        ) is True

    def test_partial_missing(self):
        assert check_keyword_existence(
            "The crystalline structure",
            keywords=["crystalline", "opaque"]
        ) is False

    def test_substring_match(self):
        # "crystalline" contains "crystal" as substring
        assert check_keyword_existence(
            "The crystalline structure",
            keywords=["crystal"]
        ) is True


# --- 4. check_forbidden_words ---
class TestCheckForbiddenWords:
    def test_pass(self):
        assert check_forbidden_words(
            "The structure is beautiful",
            forbidden_words=["ugly", "terrible"]
        ) is True

    def test_fail(self):
        assert check_forbidden_words(
            "The structure is ugly",
            forbidden_words=["ugly"]
        ) is False

    def test_word_boundary(self):
        # "categorical" contains "cat" but as a substring, not word boundary
        assert check_forbidden_words(
            "The categorical data shows",
            forbidden_words=["cat"]
        ) is True

    def test_case_insensitive(self):
        assert check_forbidden_words(
            "The structure is UGLY",
            forbidden_words=["ugly"]
        ) is False


# --- 5. check_postscript ---
class TestCheckPostscript:
    def test_pass(self):
        assert check_postscript(
            "Main text.\n\nP.S. Don't forget!",
            postscript_marker="P.S."
        ) is True

    def test_fail(self):
        assert check_postscript(
            "Main text only.",
            postscript_marker="P.S."
        ) is False

    def test_pps(self):
        assert check_postscript(
            "Main text.\n\nP.P.S Remember this!",
            postscript_marker="P.P.S"
        ) is True


# --- 6. check_end_phrase ---
class TestCheckEndPhrase:
    def test_pass(self):
        assert check_end_phrase(
            "Hello world. The end.",
            end_phrase="The end."
        ) is True

    def test_fail(self):
        assert check_end_phrase(
            "Hello world. This continues.",
            end_phrase="The end."
        ) is False

    def test_trailing_whitespace(self):
        assert check_end_phrase(
            "Hello world. The end.  \n",
            end_phrase="The end."
        ) is True

    def test_case_insensitive(self):
        assert check_end_phrase(
            "Hello world. THE END.",
            end_phrase="The end."
        ) is True


# --- 7. check_json_format ---
class TestCheckJsonFormat:
    def test_pass_object(self):
        assert check_json_format('{"key": "value"}') is True

    def test_pass_array(self):
        assert check_json_format('[1, 2, 3]') is True

    def test_fail(self):
        assert check_json_format("Not JSON at all") is False

    def test_markdown_wrapped(self):
        assert check_json_format('```json\n{"key": "value"}\n```') is True

    def test_empty(self):
        assert check_json_format("") is False


# --- 8. check_title ---
class TestCheckTitle:
    def test_pass(self):
        assert check_title("<<My Great Title>>\n\nSome content") is True

    def test_fail(self):
        assert check_title("No title here") is False

    def test_empty_brackets(self):
        # <<>> would be caught by regex since [^\n]+ requires at least 1 char
        assert check_title("<< >>") is True  # space counts as content


# --- 9. check_no_comma ---
class TestCheckNoComma:
    def test_pass(self):
        assert check_no_comma("Hello world") is True

    def test_fail(self):
        assert check_no_comma("Hello, world") is False

    def test_empty(self):
        assert check_no_comma("") is True


# --- 10. check_placeholders ---
class TestCheckPlaceholders:
    def test_pass(self):
        assert check_placeholders(
            "Send to [address] by [date]",
            num_placeholders=2
        ) is True

    def test_fail(self):
        assert check_placeholders(
            "Send to [address]",
            num_placeholders=2
        ) is False

    def test_more_than_required(self):
        assert check_placeholders(
            "[name] at [address] by [date]",
            num_placeholders=2
        ) is True


# --- 11. check_bullet_list ---
class TestCheckBulletList:
    def test_pass_star(self):
        assert check_bullet_list(
            "* Item 1\n* Item 2\n* Item 3",
            num_bullets=3
        ) is True

    def test_pass_dash(self):
        assert check_bullet_list(
            "- Item 1\n- Item 2",
            num_bullets=2
        ) is True

    def test_fail_wrong_count(self):
        assert check_bullet_list(
            "* Item 1\n* Item 2\n* Item 3",
            num_bullets=2
        ) is False

    def test_mixed(self):
        assert check_bullet_list(
            "* Item 1\n- Item 2",
            num_bullets=2
        ) is True


# --- 12. check_word_count ---
class TestCheckWordCount:
    def test_at_least_pass(self):
        assert check_word_count(
            "one two three four five",
            num_words=5, relation="at least"
        ) is True

    def test_at_least_fail(self):
        assert check_word_count(
            "one two three",
            num_words=5, relation="at least"
        ) is False

    def test_at_most_pass(self):
        assert check_word_count(
            "one two three",
            num_words=5, relation="at most"
        ) is True

    def test_at_most_fail(self):
        assert check_word_count(
            "one two three four five six",
            num_words=5, relation="at most"
        ) is False


# --- 13. check_highlighted_sections ---
class TestCheckHighlightedSections:
    def test_pass(self):
        assert check_highlighted_sections(
            "This is *highlighted* text",
            num_highlights=1
        ) is True

    def test_fail(self):
        assert check_highlighted_sections(
            "This is plain text",
            num_highlights=1
        ) is False

    def test_bold_not_counted(self):
        assert check_highlighted_sections(
            "This is **bold** text",
            num_highlights=1
        ) is False

    def test_multiple(self):
        assert check_highlighted_sections(
            "Both *first* and *second* are highlighted",
            num_highlights=2
        ) is True


# --- 14. check_repeat_prompt ---
class TestCheckRepeatPrompt:
    def test_pass(self):
        assert check_repeat_prompt(
            "What is 2+2?\n\nThe answer is 4.",
            prompt_to_repeat="What is 2+2?"
        ) is True

    def test_fail(self):
        assert check_repeat_prompt(
            "The answer is 4.",
            prompt_to_repeat="What is 2+2?"
        ) is False

    def test_whitespace_normalization(self):
        assert check_repeat_prompt(
            "What  is  2+2?\n\nThe answer is 4.",
            prompt_to_repeat="What is 2+2?"
        ) is True

    def test_empty_prompt(self):
        assert check_repeat_prompt(
            "Anything here",
            prompt_to_repeat=""
        ) is True


# --- 15. check_quotation ---
class TestCheckQuotation:
    def test_pass(self):
        assert check_quotation('"Hello world"') is True

    def test_fail(self):
        assert check_quotation("Hello world") is False

    def test_only_opening(self):
        assert check_quotation('"Hello world') is False

    def test_single_char(self):
        assert check_quotation('"') is False

    def test_multiline(self):
        assert check_quotation('"Line 1\nLine 2"') is True
