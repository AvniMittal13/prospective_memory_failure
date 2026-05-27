"""Tests for prompt assembly correctness."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promem.data.prompts import (
    assemble_c0_prompt,
    assemble_c1_prompt,
    assemble_combined_prompt,
    SYSTEM_MESSAGE,
)


SAMPLE_IFEVAL = {
    "ifeval_key": "test_key",
    "original_prompt": "Write an essay about Java. Use all uppercase letters.",
    "instruction_id": "change_case:english_capital",
    "instruction_kwargs": {},
}

SAMPLE_IFEVAL_REPEAT = {
    "ifeval_key": "test_repeat",
    "original_prompt": "Repeat then answer.",
    "instruction_id": "combination:repeat_prompt",
    "instruction_kwargs": {},
}

SAMPLE_GSM8K = [{"question": "What is 2+2?", "gold_number": "4"}]
SAMPLE_TRIVIAQA = [{"question": "Capital of France?", "answer_aliases": ["Paris"]}]
SAMPLE_MMLU = [{
    "question": "Largest organ?",
    "choices": ["Heart", "Liver", "Skin", "Brain"],
    "answer_idx": 2,
    "subject": "anatomy",
}]


class TestC0Prompt:
    def test_uses_original_prompt(self):
        result = assemble_c0_prompt(SAMPLE_IFEVAL)
        user_msg = result["messages"][1]["content"]
        assert user_msg == SAMPLE_IFEVAL["original_prompt"]

    def test_has_system_message(self):
        result = assemble_c0_prompt(SAMPLE_IFEVAL)
        assert result["messages"][0]["role"] == "system"
        assert result["messages"][0]["content"] == SYSTEM_MESSAGE

    def test_condition_is_c0(self):
        result = assemble_c0_prompt(SAMPLE_IFEVAL)
        assert result["condition"] == "C0"

    def test_no_benchmark(self):
        result = assemble_c0_prompt(SAMPLE_IFEVAL)
        assert result["benchmark"] is None


class TestC1Prompt:
    def test_no_ifeval_constraint(self):
        result = assemble_c1_prompt(SAMPLE_GSM8K, "gsm8k", 0)
        user_msg = result["messages"][1]["content"]
        assert "FORMATTING INSTRUCTION" not in user_msg
        assert "uppercase" not in user_msg.lower()

    def test_contains_task(self):
        result = assemble_c1_prompt(SAMPLE_GSM8K, "gsm8k", 0)
        user_msg = result["messages"][1]["content"]
        assert "2+2" in user_msg

    def test_condition_is_c1(self):
        result = assemble_c1_prompt(SAMPLE_GSM8K, "gsm8k", 0)
        assert result["condition"] == "C1"


class TestCombinedPrompt:
    def test_contains_constraint(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "FORMATTING INSTRUCTION" in user_msg
        assert "uppercase" in user_msg.lower() or "capital" in user_msg.lower()

    def test_contains_task(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "2+2" in user_msg

    def test_contains_reminder(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        user_msg = result["messages"][1]["content"]
        assert "Remember to follow ALL" in user_msg

    def test_repeat_prompt_sets_prompt_to_repeat(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL_REPEAT, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        assert result["prompt_to_repeat"] is not None
        assert result["prompt_to_repeat"] == result["messages"][1]["content"]

    def test_non_repeat_has_no_prompt_to_repeat(self):
        result = assemble_combined_prompt(
            SAMPLE_IFEVAL, SAMPLE_GSM8K, "C4-1", "gsm8k", 0
        )
        assert result["prompt_to_repeat"] is None
