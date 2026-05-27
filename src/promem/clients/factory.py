"""Client factory: creates the appropriate client from a ModelConfig."""

from ..config.models import ApiType, ModelConfig
from .azure_ai import AzureAIClient
from .azure_openai import AzureOpenAIClient
from .base import LLMClient


def create_client(model_config: ModelConfig) -> LLMClient:
    """Create an LLM client based on the model's API type.

    Args:
        model_config: Configuration for the target model.

    Returns:
        An LLMClient instance ready for use.
    """
    if model_config.api_type == ApiType.AZURE_OPENAI:
        return AzureOpenAIClient(model_config)
    elif model_config.api_type == ApiType.AZURE_AI:
        return AzureAIClient(model_config)
    else:
        raise ValueError(f"Unknown API type: {model_config.api_type}")
