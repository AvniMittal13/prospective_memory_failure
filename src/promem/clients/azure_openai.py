"""Azure OpenAI client for models like o4-mini, GPT-4o, etc."""

import os
import time

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncAzureOpenAI

from ..config.models import ModelConfig
from .base import LLMResponse


class AzureOpenAIClient:
    """Client for Azure OpenAI endpoints.

    Handles reasoning model differences (o4-mini):
    - Uses max_completion_tokens instead of max_tokens
    - Does NOT send temperature parameter
    - Extracts reasoning_tokens from usage details

    Uses Entra ID (DefaultAzureCredential) for authentication.
    Falls back to API key if key_env is set and non-empty.
    """

    def __init__(self, model_config: ModelConfig):
        self.config = model_config
        endpoint = os.environ[model_config.endpoint_env]
        api_key = os.environ.get(model_config.key_env, "")

        # Try Entra ID token-based auth first, fall back to API key
        try:
            credential = DefaultAzureCredential()
            token_provider = get_bearer_token_provider(
                credential, "https://cognitiveservices.azure.com/.default"
            )
            self.client = AsyncAzureOpenAI(
                azure_endpoint=endpoint,
                azure_ad_token_provider=token_provider,
                api_version=model_config.api_version,
            )
        except Exception:
            # Fall back to API key auth
            self.client = AsyncAzureOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=model_config.api_version,
            )

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse:
        params = {
            "model": self.config.deployment_name,
            "messages": messages,
        }

        if self.config.is_reasoning:
            params["max_completion_tokens"] = max_tokens
            # Reasoning models: do NOT set temperature
        else:
            params["max_tokens"] = max_tokens
            if self.config.supports_temperature:
                params["temperature"] = temperature

        t0 = time.perf_counter()
        try:
            response = await self.client.chat.completions.create(**params)
        except Exception as e:
            return LLMResponse(
                content=None,
                error=str(e),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        latency = (time.perf_counter() - t0) * 1000
        choice = response.choices[0]
        usage = response.usage

        # Extract reasoning tokens if available
        reasoning_tokens = None
        if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
            reasoning_tokens = getattr(
                usage.completion_tokens_details, "reasoning_tokens", None
            )

        return LLMResponse(
            content=choice.message.content,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=usage.total_tokens,
            model=response.model,
            finish_reason=choice.finish_reason,
            latency_ms=latency,
        )

    async def close(self) -> None:
        await self.client.close()
