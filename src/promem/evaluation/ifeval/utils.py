"""Utility functions for IFEval checkers."""

import re


def count_words(text: str) -> int:
    """Count words using regex tokenization (matches IFEval's approach).

    Splits on non-word characters, counts resulting tokens.
    """
    tokens = re.findall(r"\w+", text)
    return len(tokens)
