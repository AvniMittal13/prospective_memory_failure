"""Step 1: Prepare data — load datasets, sample, create pairings, build prompts.

Usage:
    python scripts/01_prepare_data.py

This downloads all datasets from HuggingFace, performs stratified sampling,
creates deterministic IFEval-to-benchmark pairings for each run, and assembles
all prompts into JSONL files under outputs/stimuli/.
"""

import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.config.settings import ExperimentConfig
from promem.config.conditions import Condition, CONDITION_SPECS
from promem.data.loaders import load_ifeval, load_gsm8k, load_mmlu, load_triviaqa, load_cnndm
from promem.data.samplers import (
    sample_ifeval,
    sample_benchmark,
    sample_mmlu_balanced,
    sample_gsm8k_chains,
)
from promem.data.pairings import create_pairings
from promem.data.prompts import (
    assemble_c0_prompt,
    assemble_c1_prompt,
    assemble_combined_prompt,
)


def write_jsonl(data: list[dict], path: Path):
    """Write a list of dicts as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
    print(f"  Wrote {len(data)} items to {path}")


def main():
    config = ExperimentConfig()
    cache_dir = PROJECT_ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load all datasets ──
    print("Loading datasets...")
    print("  Loading IFEval...")
    ifeval_data = load_ifeval(cache_dir)
    print(f"    {len(ifeval_data)} items loaded")

    print("  Loading GSM8K...")
    gsm8k_data = load_gsm8k(cache_dir)
    print(f"    {len(gsm8k_data)} items loaded")

    print("  Loading MMLU...")
    mmlu_data = load_mmlu(cache_dir)
    print(f"    {len(mmlu_data)} items loaded")

    print("  Loading TriviaQA...")
    triviaqa_data = load_triviaqa(cache_dir)
    print(f"    {len(triviaqa_data)} items loaded")

    print("  Loading CNN/DailyMail (with token filtering)...")
    cnndm_data = load_cnndm(cache_dir, config.cnndm_min_tokens, config.cnndm_max_tokens)
    print(f"    {len(cnndm_data)} items after filtering")

    # ── Step 2: Sample per run ──
    for run_idx in range(config.num_runs):
        run_num = run_idx + 1
        seed = config.run_seeds[run_idx]
        run_dir = config.get_stimuli_path(run_num)
        prompts_dir = run_dir / "prompts"
        print(f"\n=== Run {run_num} (seed={seed}) ===")

        # Sample IFEval (same for all runs — stratified by type)
        # Use a modified seed per run for different pairings but same pool
        ifeval_samples = sample_ifeval(ifeval_data, config.ifeval_per_type, seed=42)
        write_jsonl(ifeval_samples, run_dir / "ifeval_samples.jsonl")

        # Sample benchmarks (different per run for variety in pairings)
        triviaqa_samples = sample_benchmark(triviaqa_data, config.benchmark_sample_size, seed)
        mmlu_samples = sample_mmlu_balanced(mmlu_data, config.benchmark_sample_size, seed)
        gsm8k_chains = sample_gsm8k_chains(
            gsm8k_data,
            config.benchmark_sample_size,
            config.gsm8k_triplets,
            config.gsm8k_quintuplets,
            seed,
        )
        cnndm_samples = sample_benchmark(cnndm_data, config.cnndm_articles, seed)

        write_jsonl(triviaqa_samples, run_dir / "triviaqa_samples.jsonl")
        write_jsonl(mmlu_samples, run_dir / "mmlu_samples.jsonl")
        write_jsonl(gsm8k_chains["singles"], run_dir / "gsm8k_singles.jsonl")
        write_jsonl(cnndm_samples, run_dir / "cnndm_samples.jsonl")

        # ── Step 3: Build prompts for each condition ──

        # C0: IFEval baseline
        c0_prompts = [assemble_c0_prompt(s) for s in ifeval_samples]
        write_jsonl(c0_prompts, prompts_dir / "C0.jsonl")

        # C1: Task baselines (only run 1)
        if run_num == 1:
            c1_prompts = []
            for i, item in enumerate(triviaqa_samples):
                c1_prompts.append(assemble_c1_prompt([item], "triviaqa", i))
            for i, item in enumerate(mmlu_samples):
                c1_prompts.append(assemble_c1_prompt([item], "mmlu", i + 90))
            for i, item in enumerate(gsm8k_chains["singles"]):
                c1_prompts.append(assemble_c1_prompt([item], "gsm8k", i + 180))
            write_jsonl(c1_prompts, prompts_dir / "C1.jsonl")

        # C2: IFEval + TriviaQA
        c2_pairings = create_pairings(
            ifeval_samples, triviaqa_samples, "C2", seed
        )
        c2_prompts = [
            assemble_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C2", "triviaqa", i
            )
            for i, p in enumerate(c2_pairings)
        ]
        write_jsonl(c2_prompts, prompts_dir / "C2.jsonl")

        # C3: IFEval + MMLU
        c3_pairings = create_pairings(
            ifeval_samples, mmlu_samples, "C3", seed
        )
        c3_prompts = [
            assemble_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C3", "mmlu", i
            )
            for i, p in enumerate(c3_pairings)
        ]
        write_jsonl(c3_prompts, prompts_dir / "C3.jsonl")

        # C4-1: IFEval + 1x GSM8K
        c4_1_pairings = create_pairings(
            ifeval_samples, gsm8k_chains["singles"], "C4-1", seed,
            chain_length=1
        )
        c4_1_prompts = [
            assemble_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C4-1", "gsm8k", i
            )
            for i, p in enumerate(c4_1_pairings)
        ]
        write_jsonl(c4_1_prompts, prompts_dir / "C4-1.jsonl")

        # C4-3: IFEval + 3x GSM8K
        c4_3_pairings = create_pairings(
            ifeval_samples, gsm8k_chains["triplets"], "C4-3", seed,
            chain_length=1, num_pairings=config.gsm8k_triplets,
        )
        c4_3_prompts = [
            assemble_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C4-3", "gsm8k", i
            )
            for i, p in enumerate(c4_3_pairings)
        ]
        write_jsonl(c4_3_prompts, prompts_dir / "C4-3.jsonl")

        # C4-5: IFEval + 5x GSM8K
        c4_5_pairings = create_pairings(
            ifeval_samples, gsm8k_chains["quintuplets"], "C4-5", seed,
            chain_length=1, num_pairings=config.gsm8k_quintuplets,
        )
        c4_5_prompts = [
            assemble_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C4-5", "gsm8k", i
            )
            for i, p in enumerate(c4_5_pairings)
        ]
        write_jsonl(c4_5_prompts, prompts_dir / "C4-5.jsonl")

        # C5: IFEval + CNN/DM
        c5_pairings = create_pairings(
            ifeval_samples[:config.cnndm_articles],
            cnndm_samples, "C5", seed,
            chain_length=1, num_pairings=config.cnndm_articles,
        )
        c5_prompts = [
            assemble_combined_prompt(
                p["ifeval_sample"], p["benchmark_items"], "C5", "cnndm", i
            )
            for i, p in enumerate(c5_pairings)
        ]
        write_jsonl(c5_prompts, prompts_dir / "C5.jsonl")

    print("\nData preparation complete!")
    print(f"Stimuli saved to {PROJECT_ROOT / config.stimuli_dir}")


if __name__ == "__main__":
    main()
