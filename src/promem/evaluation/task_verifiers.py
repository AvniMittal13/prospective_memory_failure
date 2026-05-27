"""Task-specific verifiers for GSM8K, MMLU, TriviaQA, and CNN/DailyMail."""

import re
from typing import Optional


# ===== GSM8K =====

def verify_gsm8k(response: str, gold_number: str) -> bool:
    """Verify a GSM8K answer by extracting the last number from the response.

    Args:
        response: Model's full response text.
        gold_number: Ground truth number (string, e.g., "72").

    Returns:
        True if the last number in the response matches the gold answer.
    """
    cleaned = response.replace(",", "")
    numbers = re.findall(r"[-+]?\d*\.?\d+", cleaned)
    if not numbers:
        return False
    try:
        predicted = float(numbers[-1])
        expected = float(gold_number.replace(",", ""))
        return abs(predicted - expected) < 1e-6
    except ValueError:
        return False


def verify_gsm8k_chain(response: str, gold_numbers: list[str]) -> list[bool]:
    """Verify a chain of GSM8K problems.

    Splits response by problem markers, then verifies each independently.

    Args:
        response: Model's full response.
        gold_numbers: List of gold answer numbers, one per problem.

    Returns:
        List of booleans, one per problem.
    """
    # Try splitting on "Problem N:" markers first
    sections = re.split(r"Problem\s+\d+\s*:", response, flags=re.IGNORECASE)
    # First element is text before "Problem 1:", discard
    sections = [s.strip() for s in sections[1:] if s.strip()]

    # Fallback: try alternative markers
    if len(sections) < len(gold_numbers):
        sections2 = re.split(r"(?:^|\n)\s*\d+\s*[.)]\s", response)
        sections2 = [s.strip() for s in sections2[1:] if s.strip()]
        if len(sections2) >= len(gold_numbers):
            sections = sections2

    # Another fallback: "Question N:"
    if len(sections) < len(gold_numbers):
        sections3 = re.split(r"Question\s+\d+\s*:", response, flags=re.IGNORECASE)
        sections3 = [s.strip() for s in sections3[1:] if s.strip()]
        if len(sections3) >= len(gold_numbers):
            sections = sections3

    results = []
    for i, gold in enumerate(gold_numbers):
        if i < len(sections):
            results.append(verify_gsm8k(sections[i], gold))
        else:
            results.append(False)

    return results


# ===== MMLU =====

def verify_mmlu(response: str, correct_idx: int) -> bool:
    """Verify an MMLU answer using priority-based extraction.

    Args:
        response: Model's full response.
        correct_idx: Correct answer index (0-3, mapping to A-D).

    Returns:
        True if the extracted answer matches the correct one.
    """
    correct_letter = chr(65 + int(correct_idx))  # 0->A, 1->B, 2->C, 3->D

    # Strategy 1: Explicit answer patterns (highest confidence)
    explicit_patterns = [
        r"(?:the\s+)?answer\s+is\s*[:\s]*\(?([A-D])\)?",
        r"correct\s+answer\s*[:\s]*\(?([A-D])\)?",
        r"\b([A-D])\s+is\s+(?:the\s+)?correct",
        r"(?:I\s+(?:would\s+)?(?:choose|select|pick))\s+\(?([A-D])\)?",
    ]
    for pattern in explicit_patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            return match.group(1).upper() == correct_letter

    # Strategy 2: Letter at the end of response (common pattern)
    tail = response.strip()[-50:] if len(response.strip()) > 50 else response.strip()
    tail_match = re.search(r"\b([A-D])\b(?:\s*[.)\]]?\s*$)", tail)
    if tail_match:
        return tail_match.group(1).upper() == correct_letter

    # Strategy 3: First standalone A/B/C/D at word boundary
    first_match = re.search(r"\b([A-D])\b", response)
    if first_match:
        return first_match.group(1).upper() == correct_letter

    return False


# ===== TriviaQA =====

def verify_triviaqa(response: str, answer_aliases: list[str]) -> bool:
    """Verify a TriviaQA answer by checking if any alias appears in the response.

    Uses case-insensitive substring matching.

    Args:
        response: Model's full response.
        answer_aliases: List of acceptable answer strings.

    Returns:
        True if any alias is found in the response.
    """
    response_lower = response.lower().strip()
    return any(alias.lower() in response_lower for alias in answer_aliases)


# ===== CNN/DailyMail =====

def verify_cnndm(response: str, gold_highlights: str) -> float:
    """Compute ROUGE-L F1 between response and gold highlights.

    Args:
        response: Model's summary response.
        gold_highlights: Ground truth highlights from CNN/DM.

    Returns:
        ROUGE-L F1 score in [0, 1].
    """
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(gold_highlights, response)
    return scores["rougeL"].fmeasure
