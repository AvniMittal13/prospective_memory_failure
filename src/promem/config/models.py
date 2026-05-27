"""Model configuration and registry."""

from dataclasses import dataclass
from enum import Enum


class ApiType(str, Enum):
    AZURE_OPENAI = "azure_openai"
    AZURE_AI = "azure_ai"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a single LLM."""

    name: str  # Human-readable name
    model_id: str  # Key for file paths, CLI args
    deployment_name: str  # Actual deployment/model name for API calls
    api_type: ApiType
    endpoint_env: str  # Env var name for the endpoint URL
    key_env: str  # Env var name for the API key
    api_version: str = "2025-01-01-preview"
    is_reasoning: bool = False
    supports_temperature: bool = True
    supports_system_message: bool = True
    max_tokens_param: str = "max_tokens"  # "max_completion_tokens" for reasoning


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "o4-mini": ModelConfig(
        name="o4-mini",
        model_id="o4-mini",
        deployment_name="o4-mini",
        api_type=ApiType.AZURE_OPENAI,
        endpoint_env="AZURE_OPENAI_ENDPOINT",
        key_env="AZURE_OPENAI_API_KEY",
        is_reasoning=True,
        supports_temperature=False,
        max_tokens_param="max_completion_tokens",
    ),
    "deepseek-v3.1": ModelConfig(
        name="DeepSeek-V3.1",
        model_id="deepseek-v3.1",
        deployment_name="DeepSeek-V3.1",
        api_type=ApiType.AZURE_AI,
        endpoint_env="DEEPSEEK_ENDPOINT",
        key_env="DEEPSEEK_API_KEY",
    ),
    "llama-3.3-70b": ModelConfig(
        name="Llama-3.3-70B-Instruct",
        model_id="llama-3.3-70b",
        deployment_name="Llama-3.3-70B-Instruct",
        api_type=ApiType.AZURE_AI,
        endpoint_env="LLAMA_ENDPOINT",
        key_env="LLAMA_API_KEY",
    ),
}
