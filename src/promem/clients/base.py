"""Base types for LLM clients."""

from dataclasses import dataclass, field
from typing import Optional, Protocol


@dataclass
class LLMResponse:
    """Standardized response from any LLM provider."""

    content: Optional[str]  # Response text (None if error)
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: Optional[int] = None  # For reasoning models
    total_tokens: int = 0
    model: str = ""  # Model name returned by API
    finish_reason: str = ""  # "stop", "length", etc.
    error: Optional[str] = None
    latency_ms: float = 0.0


class LLMClient(Protocol):
    """Protocol for LLM client implementations."""

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse: ...

    async def close(self) -> None: ...
