"""Async experiment runner with retries and JSONL checkpointing."""

import asyncio
import json
import time
from pathlib import Path
from typing import Optional

from ..clients.base import LLMClient
from ..config.models import ModelConfig
from ..config.settings import ExperimentConfig
from .rate_limiter import AdaptiveRateLimiter


class ExperimentRunner:
    """Async runner with concurrency control, retries, and JSONL checkpointing.

    Each completed call is immediately appended to a JSONL file, enabling
    resume on failure. Existing completions are detected by loading the
    checkpoint file and building a set of completed prompt keys.
    """

    def __init__(
        self,
        client: LLMClient,
        model_config: ModelConfig,
        experiment_config: ExperimentConfig,
        rate_limiter: Optional[AdaptiveRateLimiter] = None,
    ):
        self.client = client
        self.model_config = model_config
        self.config = experiment_config
        self.rate_limiter = rate_limiter
        self.semaphore = asyncio.Semaphore(experiment_config.max_concurrency)

    async def run_condition(
        self,
        prompts: list[dict],
        output_path: Path,
        run_id: int = 1,
    ) -> list[dict]:
        """Run all prompts for a single model/condition/run.

        Resumable: reads existing output file and skips completed items.

        Args:
            prompts: List of assembled prompt dicts.
            output_path: Path to JSONL output file.
            run_id: Run number (for logging).

        Returns:
            All results (including previously completed ones).
        """
        completed_keys = self._load_completed_keys(output_path)
        remaining = [
            p for p in prompts if self._prompt_key(p) not in completed_keys
        ]

        if not remaining:
            print(f"  All {len(prompts)} items already completed, skipping.")
            return self._load_results(output_path)

        print(
            f"  Model={self.model_config.name} | "
            f"Run={run_id} | "
            f"Done={len(completed_keys)} | "
            f"Remaining={len(remaining)}"
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        tasks = [
            self._process_one(prompt, output_path)
            for prompt in remaining
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Log any unexpected exceptions
        for r in results:
            if isinstance(r, Exception):
                print(f"  Unexpected error: {r}")

        return self._load_results(output_path)

    async def _process_one(self, prompt: dict, output_path: Path) -> dict:
        """Process a single prompt with retries and rate limiting."""
        async with self.semaphore:
            if self.rate_limiter:
                await self.rate_limiter.acquire()

            result = None
            last_error = None

            for attempt in range(self.config.max_retries):
                try:
                    response = await self.client.complete(
                        messages=prompt["messages"],
                        max_tokens=self.config.default_max_tokens,
                        temperature=self.config.default_temperature,
                    )

                    if response.error:
                        last_error = response.error
                        if "429" in response.error or "rate" in response.error.lower():
                            if self.rate_limiter:
                                self.rate_limiter.report_429()
                            delay = max(
                                self.config.retry_base_delay * (2 ** attempt),
                                10.0,
                            )
                        else:
                            delay = min(
                                self.config.retry_base_delay * (2 ** attempt),
                                self.config.retry_max_delay,
                            )
                        await asyncio.sleep(delay)
                        continue

                    if self.rate_limiter:
                        self.rate_limiter.report_success()

                    result = {
                        **{k: v for k, v in prompt.items() if k != "messages"},
                        "messages": prompt["messages"],
                        "response_text": response.content,
                        "model_returned": response.model,
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "reasoning_tokens": response.reasoning_tokens,
                        "total_tokens": response.total_tokens,
                        "finish_reason": response.finish_reason,
                        "latency_ms": response.latency_ms,
                        "timestamp": time.time(),
                        "error": None,
                    }
                    break

                except Exception as e:
                    last_error = str(e)
                    delay = min(
                        self.config.retry_base_delay * (2 ** attempt),
                        self.config.retry_max_delay,
                    )
                    if "429" in str(e) or "rate" in str(e).lower():
                        delay = max(delay, 10.0)
                        if self.rate_limiter:
                            self.rate_limiter.report_429()
                    await asyncio.sleep(delay)

            if result is None:
                result = {
                    **{k: v for k, v in prompt.items() if k != "messages"},
                    "messages": prompt["messages"],
                    "response_text": None,
                    "error": last_error,
                    "timestamp": time.time(),
                }

            self._append_jsonl(output_path, result)
            return result

    @staticmethod
    def _prompt_key(prompt: dict) -> str:
        """Generate a unique key for a prompt to detect completion."""
        parts = [
            str(prompt.get("condition", "")),
            str(prompt.get("ifeval_key", "none")),
            str(prompt.get("benchmark_idx", prompt.get("pairing_idx", "none"))),
        ]
        return "|".join(parts)

    @staticmethod
    def _load_completed_keys(path: Path) -> set:
        """Load completed prompt keys from existing JSONL checkpoint."""
        if not path.exists():
            return set()
        keys = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    parts = [
                        str(item.get("condition", "")),
                        str(item.get("ifeval_key", "none")),
                        str(item.get("benchmark_idx", item.get("pairing_idx", "none"))),
                    ]
                    keys.add("|".join(parts))
                except json.JSONDecodeError:
                    # Corrupt last line — skip it
                    continue
        return keys

    @staticmethod
    def _append_jsonl(path: Path, item: dict):
        """Append a single JSON line to file."""
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

    @staticmethod
    def _load_results(path: Path) -> list[dict]:
        """Load all results from a JSONL file."""
        results = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return results
