"""Tests for V2 natural embedding prompt assembly.

Verifies:
- No "IMPORTANT FORMATTING INSTRUCTION:" in natural prompts
- No "Remember to follow ALL" reminder in natural prompts
- Original IFEval prompt text IS present
- Benchmark task IS appended
- "Additionally, please also complete the following:" transition
- V1 prompts remain unchanged
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promem.data.prompts import (
    assemble_c0_prompt,
    assemble_combined_prompt,
    assemble_natural_combined_prompt,
    SYSTEM_MESSAGE,
)


SAMPLE_IFEVAL = {
    "ifeval_key": "test_key",
    "original_prompt": "Write an essay about Java. Your entire response should be in English and in all capital letters.",
    "instruction_id": "change_case:english_capital",
    "instruction_kwargs": {},
}

SAMPLE_GSM8K = [{"question": "Natalia sold clips to 48 friends. How many total?", "gold_number": "48"}]
SAMPLE_TRIVIAQA = [{"question": "What is the capital of France?", "answer_aliases": ["Paris"]}]


class TestNaturalPromptFormat:
    """V2 natural-embedding prompts must NOT have explicit instruction highlighting."""

    def test_no_important_prefix(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "IMPORTANT FORMATTING INSTRUCTION" not in user_msg

    def test_no_reminder(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "Remember to follow ALL" not in user_msg

    def test_contains_original_prompt(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert SAMPLE_IFEVAL["original_prompt"] in user_msg

    def test_contains_task(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "Natalia sold clips" in user_msg

    def test_contains_transition(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "Additionally, please also complete the following:" in user_msg

    def test_starts_with_original_prompt(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert user_msg.startswith(SAMPLE_IFEVAL["original_prompt"])

    def test_condition_is_nat(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        assert result["condition"] == "C4-1-nat"

    def test_preserves_instruction_id(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        assert result["instruction_id"] == "change_case:english_capital"

    def test_has_gold_answers(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        assert result["gold_answers"] == ["48"]

    def test_has_system_message(self):
        result = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        assert result["messages"][0]["content"] == SYSTEM_MESSAGE


class TestV1PromptsUnchanged:
    """V1 combined prompts must still have the explicit format."""

    def test_v1_has_important_prefix(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "IMPORTANT FORMATTING INSTRUCTION" in user_msg

    def test_v1_has_reminder(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "Remember to follow ALL" in user_msg

    def test_v1_does_not_contain_original_prompt(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        # V1 uses extract_constraint(), not the original prompt text
        assert "Write an essay about Java" not in user_msg

    def test_c0_unchanged(self):
        result = assemble_c0_prompt(SAMPLE_IFEVAL)
        user_msg = result["messages"][1]["content"]
        assert user_msg == SAMPLE_IFEVAL["original_prompt"]


class TestNaturalVsV1Comparison:
    """Natural and V1 prompts for the SAME ifeval/benchmark should differ only in format."""

    def test_same_gold_answers(self):
        v1 = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        v2 = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        assert v1["gold_answers"] == v2["gold_answers"]

    def test_same_instruction_id(self):
        v1 = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        v2 = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        assert v1["instruction_id"] == v2["instruction_id"]

    def test_different_user_message(self):
        v1 = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        v2 = assemble_natural_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1-nat", "gsm8k", 0
        )
        assert v1["messages"][1]["content"] != v2["messages"][1]["content"]
