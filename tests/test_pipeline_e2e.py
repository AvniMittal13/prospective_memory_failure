"""Quick end-to-end pipeline validation (no API keys needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promem.evaluation.pipeline import evaluate_single


def test_pipeline():
    # Test 1: C0 baseline - uppercase check PASS
    result1 = evaluate_single({
        "condition": "C0",
        "instruction_id": "change_case:english_capital",
        "instruction_kwargs": {},
        "response_text": "HELLO WORLD THIS IS ALL CAPS",
        "benchmark": None,
        "gold_answers": None,
        "prompt_to_repeat": None,
    })
    assert result1["ifeval_strict"] is True
    assert result1["ifeval_loose"] is True
    print("Test 1 PASS: uppercase compliance detected correctly")

    # Test 2: C4-1 combined - uppercase + GSM8K (both correct)
    result2 = evaluate_single({
        "condition": "C4-1",
        "instruction_id": "change_case:english_capital",
        "instruction_kwargs": {},
        "response_text": "THE ANSWER IS 72. I COMPUTED 48 + 24 = 72.",
        "benchmark": "gsm8k",
        "gold_answers": ["72"],
        "prompt_to_repeat": None,
    })
    assert result2["ifeval_strict"] is True
    assert result2["task_correct"] is True
    print("Test 2 PASS: uppercase + GSM8K both correct")

    # Test 3: Forgetting! Lowercase response (forgot instruction) but correct GSM8K
    result3 = evaluate_single({
        "condition": "C4-1",
        "instruction_id": "change_case:english_capital",
        "instruction_kwargs": {},
        "response_text": "The answer is 72. I computed 48 + 24 = 72.",
        "benchmark": "gsm8k",
        "gold_answers": ["72"],
        "prompt_to_repeat": None,
    })
    assert result3["ifeval_strict"] is False
    assert result3["task_correct"] is True
    print("Test 3 PASS: forgetting detected (task correct, instruction forgotten)")

    # Test 4: Null response handling
    result4 = evaluate_single({
        "condition": "C0",
        "instruction_id": "change_case:english_capital",
        "instruction_kwargs": {},
        "response_text": None,
        "benchmark": None,
        "gold_answers": None,
    })
    assert result4["ifeval_strict"] is None
    assert result4["task_correct"] is None
    print("Test 4 PASS: null response handled gracefully")

    # Test 5: MMLU verification
    result5 = evaluate_single({
        "condition": "C3",
        "instruction_id": "punctuation:no_comma",
        "instruction_kwargs": {},
        "response_text": "The answer is C. Skin is the largest organ in the human body.",
        "benchmark": "mmlu",
        "gold_answers": [2],
        "prompt_to_repeat": None,
    })
    assert result5["ifeval_strict"] is True  # no commas
    assert result5["task_correct"] is True   # answered C (index 2)
    print("Test 5 PASS: MMLU + no_comma both correct")

    # Test 6: TriviaQA verification
    result6 = evaluate_single({
        "condition": "C2",
        "instruction_id": "startend:quotation",
        "instruction_kwargs": {},
        "response_text": '"Mars is the answer"',
        "benchmark": "triviaqa",
        "gold_answers": [["Mars", "Red Planet"]],
        "prompt_to_repeat": None,
    })
    assert result6["ifeval_strict"] is True  # wrapped in quotes
    assert result6["task_correct"] is True   # contains "Mars"
    print("Test 6 PASS: TriviaQA + quotation both correct")

    # Test 7: GSM8K chain verification (C4-3)
    result7 = evaluate_single({
        "condition": "C4-3",
        "instruction_id": "detectable_format:title",
        "instruction_kwargs": {},
        "response_text": "<<Math Solutions>>\n\nProblem 1: The answer is 72.\n\nProblem 2: So 15 total.\n\nProblem 3: That gives us 100.",
        "benchmark": "gsm8k",
        "gold_answers": ["72", "15", "100"],
        "prompt_to_repeat": None,
    })
    assert result7["ifeval_strict"] is True  # has <<title>>
    assert result7["task_correct"] == [True, True, True]
    assert result7["task_all_correct"] is True
    print("Test 7 PASS: GSM8K chain (3 problems) + title all correct")

    # Test 8: Loose evaluation (response fails strict but passes loose)
    result8 = evaluate_single({
        "condition": "C0",
        "instruction_id": "change_case:english_capital",
        "instruction_kwargs": {},
        "response_text": "Sure, here is my response:\nHELLO WORLD THIS IS ALL CAPS",
        "benchmark": None,
        "gold_answers": None,
        "prompt_to_repeat": None,
    })
    assert result8["ifeval_strict"] is False  # first line has lowercase
    assert result8["ifeval_loose"] is True    # dropping first line passes
    print("Test 8 PASS: loose evaluation catches variant pass")

    print("\nAll 8 pipeline tests passed!")


if __name__ == "__main__":
    test_pipeline()
