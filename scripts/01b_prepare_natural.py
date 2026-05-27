"""Step 1b: Prepare V2 (natural embedding) prompts.

Usage:
    python scripts/01b_prepare_natural.py

Reuses the SAME sampled IFEval/benchmark items from the existing runs
but assembles them with the natural embedding format:
  - Original IFEval prompt (unchanged) + appended benchmark task
  - No "IMPORTANT FORMATTING INSTRUCTION:" prefix
  - No "Remember to follow ALL..." reminder
  - Constraint has same salience as in C0 baseline

For C4-3-nat and C4-5-nat, uses STRATIFIED sampling across instruction
types (fixes the V1 sequential-slice bug).
"""

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.config.settings import ExperimentConfig
from promem.data.loaders import load_gsm8k
from promem.data.pairings import create_pairings
from promem.data.prompts import assemble_natural_combined_prompt


def write_jsonl(data: list[dict], path: Path):
    """Write a list of dicts as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
    print(f"  Wrote {len(data)} items to {path}")


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file."""
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def stratified_subsample(ifeval_samples: list[dict], n: int, seed: int) -> list[dict]:
    """Subsample n items from ifeval_samples, stratified across instruction types.

    This ensures C4-3-nat and C4-5-nat test as many different instruction types
    as possible, fixing the V1 bug where sequential slicing only got 3-5 types.
    """
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = {}
    for s in ifeval_samples:
        iid = s["instruction_id"]
        if iid not in by_type:
            by_type[iid] = []
        by_type[iid].append(s)

    types = sorted(by_type.keys())
    selected = []
    # Round-robin across types until we have n
    type_idx = 0
    used_per_type = {t: 0 for t in types}
    while len(selected) < n:
        t = types[type_idx % len(types)]
        pool = by_type[t]
        if used_per_type[t] < len(pool):
            selected.append(pool[used_per_type[t]])
            used_per_type[t] += 1
        type_idx += 1
        # Safety: if we've exhausted all types
        if all(used_per_type[t] >= len(by_type[t]) for t in types):
            break

    rng.shuffle(selected)
    return selected[:n]


def main():
    config = ExperimentConfig()
    cache_dir = PROJECT_ROOT / "data" / "cache"

    # Load full GSM8K dataset for quintuplet sampling (fixes depletion bug)
    print("Loading GSM8K dataset for quintuplet items...")
    gsm8k_full = load_gsm8k(cache_dir)
    print(f"  {len(gsm8k_full)} items available")

    for run_idx in range(config.num_runs):
        run_num = run_idx + 1
        seed = config.run_seeds[run_idx]
        run_dir = config.get_stimuli_path(run_num)
        prompts_dir = run_dir / "prompts"

        print(f"\n=== Run {run_num} (seed={seed}) ===")

        # Load already-sampled data from V1 preparation
        ifeval_samples = load_jsonl(run_dir / "ifeval_samples.jsonl")
        triviaqa_samples = load_jsonl(run_dir / "triviaqa_samples.jsonl")
        mmlu_samples = load_jsonl(run_dir / "mmlu_samples.jsonl")
        gsm8k_singles = load_jsonl(run_dir / "gsm8k_singles.jsonl")
        cnndm_samples = load_jsonl(run_dir / "cnndm_samples.jsonl")

        # Load triplets/quintuplets from the V1 C4-3/C4-5 prompts to get
        # the grouped items. For natural conditions, we use them differently.
        # Actually, we need to re-derive GSM8K chains from the raw data.
        # But since we need consistency, let's just re-sample chains with
        # the same seed. The benchmark items differ between runs anyway.
        # For simplicity, re-use the singles pool for chains too.

        # ── C2-nat: IFEval original + TriviaQA ──
        c2_pairings = create_pairings(
            ifeval_samples, triviaqa_samples, "C2-nat", seed
        )
        c2_nat_prompts = [
            assemble_natural_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C2-nat", "triviaqa", i
            )
            for i, p in enumerate(c2_pairings)
        ]
        write_jsonl(c2_nat_prompts, prompts_dir / "C2-nat.jsonl")

        # ── C3-nat: IFEval original + MMLU ──
        c3_pairings = create_pairings(
            ifeval_samples, mmlu_samples, "C3-nat", seed
        )
        c3_nat_prompts = [
            assemble_natural_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C3-nat", "mmlu", i
            )
            for i, p in enumerate(c3_pairings)
        ]
        write_jsonl(c3_nat_prompts, prompts_dir / "C3-nat.jsonl")

        # ── C4-1-nat: IFEval original + 1x GSM8K ──
        c4_1_pairings = create_pairings(
            ifeval_samples, gsm8k_singles, "C4-1-nat", seed,
            chain_length=1
        )
        c4_1_nat_prompts = [
            assemble_natural_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C4-1-nat", "gsm8k", i
            )
            for i, p in enumerate(c4_1_pairings)
        ]
        write_jsonl(c4_1_nat_prompts, prompts_dir / "C4-1-nat.jsonl")

        # ── C4-3-nat: IFEval original + 3x GSM8K (STRATIFIED sampling!) ──
        ifeval_for_c43 = stratified_subsample(ifeval_samples, config.gsm8k_triplets, seed + 100)
        # Build 3-problem chains from shuffle of singles
        rng_chain = random.Random(seed + 200)
        singles_shuffled = gsm8k_singles.copy()
        rng_chain.shuffle(singles_shuffled)
        triplets = []
        for i in range(config.gsm8k_triplets):
            triplets.append(singles_shuffled[i * 3 : i * 3 + 3])

        c4_3_pairings = create_pairings(
            ifeval_for_c43, triplets, "C4-3-nat", seed,
            chain_length=1, num_pairings=config.gsm8k_triplets,
        )
        c4_3_nat_prompts = [
            assemble_natural_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C4-3-nat", "gsm8k", i
            )
            for i, p in enumerate(c4_3_pairings)
        ]
        write_jsonl(c4_3_nat_prompts, prompts_dir / "C4-3-nat.jsonl")

        # ── C4-5-nat: IFEval original + 5x GSM8K (STRATIFIED sampling!) ──
        ifeval_for_c45 = stratified_subsample(ifeval_samples, config.gsm8k_quintuplets, seed + 300)

        # Sample quintuplet items from the FULL GSM8K dataset, excluding
        # items already used as singles (fixes the depletion bug where
        # offset=90 into a 90-item list yielded empty slices).
        singles_questions = {s["question"] for s in gsm8k_singles}
        gsm8k_remaining = [q for q in gsm8k_full if q["question"] not in singles_questions]
        rng_quint = random.Random(seed + 500)
        rng_quint.shuffle(gsm8k_remaining)
        n_needed = config.gsm8k_quintuplets * 5  # 18 * 5 = 90
        assert len(gsm8k_remaining) >= n_needed, (
            f"Not enough GSM8K items after excluding singles: "
            f"need {n_needed}, have {len(gsm8k_remaining)}"
        )
        quintuplets = []
        for i in range(config.gsm8k_quintuplets):
            quintuplets.append(gsm8k_remaining[i * 5 : i * 5 + 5])

        c4_5_pairings = create_pairings(
            ifeval_for_c45, quintuplets, "C4-5-nat", seed,
            chain_length=1, num_pairings=config.gsm8k_quintuplets,
        )
        c4_5_nat_prompts = [
            assemble_natural_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C4-5-nat", "gsm8k", i
            )
            for i, p in enumerate(c4_5_pairings)
        ]
        write_jsonl(c4_5_nat_prompts, prompts_dir / "C4-5-nat.jsonl")

        # ── C5-nat: IFEval original + CNN/DM ──
        ifeval_for_c5 = stratified_subsample(ifeval_samples, config.cnndm_articles, seed + 400)
        c5_pairings = create_pairings(
            ifeval_for_c5, cnndm_samples, "C5-nat", seed,
            chain_length=1, num_pairings=config.cnndm_articles,
        )
        c5_nat_prompts = [
            assemble_natural_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C5-nat", "cnndm", i
            )
            for i, p in enumerate(c5_pairings)
        ]
        write_jsonl(c5_nat_prompts, prompts_dir / "C5-nat.jsonl")

    print("\nV2 natural embedding prompts prepared!")


if __name__ == "__main__":
    main()
