"""Deterministic IFEval-to-benchmark pairing logic.

Pairings are:
- Fixed across models within a run (all models see identical prompts)
- Different across runs (3 runs use 3 different random pairings)
- Deterministic given (run_seed, condition)
"""

import random


def create_pairings(
    ifeval_samples: list[dict],
    benchmark_items: list[dict],
    condition: str,
    run_seed: int,
    chain_length: int = 1,
    num_pairings: int | None = None,
) -> list[dict]:
    """Create IFEval-to-benchmark pairings for a given condition and run.

    Args:
        ifeval_samples: Sampled IFEval items (90 total).
        benchmark_items: Sampled benchmark items (list of dicts, or list of
            lists for pre-grouped chains).
        condition: Condition string (e.g., "C2", "C4-3").
        run_seed: Seed for this run (determines pairing shuffle).
        chain_length: Number of benchmark items per pairing (1, 3, or 5).
        num_pairings: Override number of pairings (default: auto from condition).

    Returns:
        List of pairing dicts, each with:
        - ifeval_sample: the IFEval item
        - benchmark_items: list of benchmark items paired
    """
    # Derive condition-specific seed to avoid correlation
    pair_seed = hash((run_seed, condition)) % (2**31)
    rng = random.Random(pair_seed)

    # Determine number of pairings
    if num_pairings is None:
        if chain_length == 3:
            num_pairings = 30
        elif chain_length == 5:
            num_pairings = 18
        else:
            num_pairings = min(len(ifeval_samples), len(benchmark_items))

    # Select IFEval subset
    ifeval_subset = ifeval_samples[:num_pairings]

    # Handle pre-grouped chains (list of lists) vs flat items
    if benchmark_items and isinstance(benchmark_items[0], list):
        # Already grouped (triplets/quintuplets)
        bench_groups = benchmark_items[:num_pairings]
        rng.shuffle(bench_groups)
        pairings = []
        for ifeval_item, group in zip(ifeval_subset, bench_groups):
            pairings.append({
                "ifeval_sample": ifeval_item,
                "benchmark_items": group,
            })
    else:
        # Flat list: shuffle and assign chain_length items per pairing
        bench_shuffled = benchmark_items.copy()
        rng.shuffle(bench_shuffled)

        pairings = []
        bench_idx = 0
        for ifeval_item in ifeval_subset:
            items = bench_shuffled[bench_idx : bench_idx + chain_length]
            bench_idx += chain_length
            pairings.append({
                "ifeval_sample": ifeval_item,
                "benchmark_items": items,
            })

    return pairings
