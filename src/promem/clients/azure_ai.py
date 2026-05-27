"""Azure AI Inference client for OpenAI-compatible endpoints.

Used for DeepSeek and Llama models deployed via Azure AI.
"""

import os
import time

from azure.identity import DefaultAzureCredential
from openai import AsyncOpenAI

from ..config.models import ModelConfig
from .base import LLMResponse


class _TokenRefreshingCredential:
    """Wraps DefaultAzureCredential with token caching and auto-refresh."""

    def __init__(self):
        self._credential = DefaultAzureCredential()
        self._token = None
        self._expires_on = 0

    def get_token(self) -> str:
        now = time.time()
        # Refresh if token is missing or expires within 5 minutes
        if self._token is None or now >= (self._expires_on - 300):
            result = self._credential.get_token(
                "https://cognitiveservices.azure.com/.default"
            )
            self._token = result.token
            self._expires_on = result.expires_on
        return self._token


class AzureAIClient:
    """Client for Azure AI Inference endpoints (OpenAI-compatible).

    Differences from AzureOpenAIClient:
    - Uses AsyncOpenAI (not AsyncAzureOpenAI)
    - base_url is the full endpoint URL
    - No api_version parameter

    Uses Entra ID (DefaultAzureCredential) for authentication with
    auto-refresh for long-running experiments. Falls back to API key.
    """

    def __init__(self, model_config: ModelConfig):
        self.config = model_config
        self._base_url = os.environ[model_config.endpoint_env]
        self._api_key_fallback = os.environ.get(model_config.key_env, "")
        self._token_cred = None

        # Try Entra ID token-based auth first, fall back to API key
        try:
            self._token_cred = _TokenRefreshingCredential()
            token = self._token_cred.get_token()
            self.client = AsyncOpenAI(
                base_url=self._base_url,
                api_key=token,
            )
        except Exception:
            self._token_cred = None
            self.client = AsyncOpenAI(
                base_url=self._base_url,
                api_key=self._api_key_fallback,
            )

    def _refresh_client_token(self):
        """Refresh the token on the client if using Entra ID auth."""
        if self._token_cred is not None:
            token = self._token_cred.get_token()
            self.client = AsyncOpenAI(
                base_url=self._base_url,
                api_key=token,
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
            "max_tokens": max_tokens,
        }
        if self.config.supports_temperature:
            params["temperature"] = temperature

        t0 = time.perf_counter()
        try:
            # Refresh token if needed (for long-running experiments)
            self._refresh_client_token()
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

        return LLMResponse(
            content=choice.message.content,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            reasoning_tokens=None,
            total_tokens=usage.total_tokens,
            model=response.model,
            finish_reason=choice.finish_reason,
            latency_ms=latency,
        )

    async def close(self) -> None:
        await self.client.close()
