"""Tests for task verifiers (GSM8K, MMLU, TriviaQA)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promem.evaluation.task_verifiers import (
    verify_gsm8k,
    verify_gsm8k_chain,
    verify_mmlu,
    verify_triviaqa,
)


# --- GSM8K ---
class TestVerifyGsm8k:
    def test_exact_match(self):
        assert verify_gsm8k("The answer is 72.", "72") is True

    def test_last_number(self):
        assert verify_gsm8k("Step 1: 48/2=24. Step 2: 48+24=72", "72") is True

    def test_wrong_answer(self):
        assert verify_gsm8k("I think 73.", "72") is False

    def test_no_numbers(self):
        assert verify_gsm8k("No numbers here.", "72") is False

    def test_comma_in_number(self):
        assert verify_gsm8k("The total is 1,234.", "1234") is True

    def test_decimal(self):
        assert verify_gsm8k("The result is 3.5.", "3.5") is True

    def test_negative(self):
        assert verify_gsm8k("The answer is -15.", "-15") is True


class TestVerifyGsm8kChain:
    def test_two_problems(self):
        response = (
            "Problem 1: The answer is 72.\n\n"
            "Problem 2: The answer is 15."
        )
        results = verify_gsm8k_chain(response, ["72", "15"])
        assert results == [True, True]

    def test_partial_correct(self):
        response = (
            "Problem 1: The answer is 72.\n\n"
            "Problem 2: The answer is 20."
        )
        results = verify_gsm8k_chain(response, ["72", "15"])
        assert results == [True, False]

    def test_missing_section(self):
        response = "Problem 1: The answer is 72."
        results = verify_gsm8k_chain(response, ["72", "15"])
        assert results == [True, False]


# --- MMLU ---
class TestVerifyMmlu:
    def test_explicit_answer(self):
        assert verify_mmlu("The answer is B", 1) is True

    def test_choose_pattern(self):
        assert verify_mmlu("I would choose A", 0) is True

    def test_tail_letter(self):
        assert verify_mmlu("After analysis, the correct option is C.", 2) is True

    def test_wrong(self):
        assert verify_mmlu("The answer is A", 1) is False

    def test_first_standalone(self):
        assert verify_mmlu("B) Liver is the answer", 1) is True


# --- TriviaQA ---
class TestVerifyTriviaqa:
    def test_exact_alias(self):
        assert verify_triviaqa("Mars", ["Mars", "mars"]) is True

    def test_alias_in_sentence(self):
        assert verify_triviaqa("The answer is Mars.", ["Mars"]) is True

    def test_alternative_alias(self):
        assert verify_triviaqa("The Red Planet", ["Mars", "Red Planet"]) is True

    def test_no_match(self):
        assert verify_triviaqa("Jupiter", ["Mars", "Red Planet"]) is False

    def test_case_insensitive(self):
        assert verify_triviaqa("MARS", ["Mars"]) is True
