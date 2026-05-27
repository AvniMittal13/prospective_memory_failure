"""Quick API connectivity test for all 3 models."""
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
load_dotenv(PROJECT_ROOT / ".env")

from promem.config.models import MODEL_REGISTRY
from promem.clients.factory import create_client


async def test_model(model_id: str):
    config = MODEL_REGISTRY[model_id]
    client = create_client(config)
    print(f"\nTesting {config.name} ({config.api_type.value})...")
    try:
        response = await client.complete(
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Say 'hello' and nothing else."},
            ],
            max_tokens=50,
        )
        if response.error:
            print(f"  ERROR: {response.error}")
        else:
            print(f"  OK: '{response.content}' ({response.total_tokens} tokens, {response.latency_ms:.0f}ms)")
    except Exception as e:
        print(f"  EXCEPTION: {e}")
    finally:
        await client.close()


async def main():
    for model_id in MODEL_REGISTRY:
        await test_model(model_id)
    print("\nDone!")


if __name__ == "__main__":
    asyncio.run(main())
