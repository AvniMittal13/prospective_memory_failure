"""Step 1 – Stacking experiment: prepare multi-constraint prompts.

Creates prompts for:
  (A) Safe-pool test  – N ∈ {1,2,3,5} × M ∈ {0,1,3} × R ∈ {off,on}
  (B) Soft-tension ablation – 4 pre-defined tension pairs, same M×R grid

10 prompt sets per cell, 1 run only.

Outputs:
    outputs/stimuli/stacking/safe/<cell>.jsonl
    outputs/stimuli/stacking/tension/<cell>.jsonl
"""

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.data.loaders import load_gsm8k, load_ifeval
from promem.data.stacking import (
    BASE_TOPICS,
    SAFE_POOL,
    SAFE_POOL_CONFLICTS,
    SOFT_TENSION_PAIRS,
    assemble_stacked_prompt,
    sample_compatible_sets,
)
from promem.data.ifeval_templates import extract_constraint

SEED = 42
N_SETS = 10  # prompt sets per cell
N_VALUES = [1, 2, 3, 5]
M_VALUES = [0, 1, 3]
R_VALUES = [False, True]

CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def _get_default_kwargs(inst_id: str, ifeval_data: list[dict]) -> dict:
    """Get realistic kwargs for a given instruction type from the IFEval data."""
    for item in ifeval_data:
        inst_ids = item.get("instruction_id_list", [])
        raw_kwargs = item.get("kwargs", [])
        for idx, iid in enumerate(inst_ids):
            if iid == inst_id and idx < len(raw_kwargs):
                kw = {k: v for k, v in raw_kwargs[idx].items() if v is not None}
                if kw:
                    return kw
    # Fallback defaults in case IFEval data doesn't have a match
    DEFAULTS = {
        "change_case:english_capital": {},
        "change_case:english_lowercase": {},
        "keywords:existence": {"keywords": ["energy", "global"]},
        "keywords:forbidden_words": {"forbidden_words": ["however", "therefore"]},
        "detectable_content:postscript": {"postscript_marker": "P.S."},
        "startend:end_checker": {"end_phrase": "Hope this helps."},
        "detectable_format:json_format": {},
        "detectable_format:title": {},
        "punctuation:no_comma": {},
        "detectable_content:number_placeholders": {"num_placeholders": 3},
        "detectable_format:number_bullet_lists": {"num_bullets": 3},
        "length_constraints:number_words": {"relation": "at least", "num_words": 150},
        "detectable_format:number_highlighted_sections": {"num_highlights": 2},
        "combination:repeat_prompt": {},
        "startend:quotation": {},
    }
    return DEFAULTS.get(inst_id, {})


def _build_kwargs_pool(ifeval_data: list[dict]) -> dict[str, list[dict]]:
    """Build a pool of realistic kwargs for each instruction type from IFEval."""
    from collections import defaultdict
    pool = defaultdict(list)
    for item in ifeval_data:
        inst_ids = item.get("instruction_id_list", [])
        raw_kwargs = item.get("kwargs", [])
        for idx, iid in enumerate(inst_ids):
            if idx < len(raw_kwargs):
                kw = {k: v for k, v in raw_kwargs[idx].items() if v is not None}
                if kw or iid in (
                    "change_case:english_capital",
                    "change_case:english_lowercase",
                    "punctuation:no_comma",
                    "detectable_format:json_format",
                    "detectable_format:title",
                    "startend:quotation",
                ):
                    pool[iid].append(kw)
    return dict(pool)


def _sample_kwargs(inst_id: str, kwargs_pool: dict, rng: random.Random) -> dict:
    """Pick a random set of kwargs for an instruction type."""
    pool = kwargs_pool.get(inst_id, [])
    if pool:
        return rng.choice(pool)
    return _get_default_kwargs(inst_id, [])


def prepare_safe_pool(
    gsm8k_data: list[dict],
    kwargs_pool: dict,
    out_dir: Path,
):
    """Generate safe-pool stacking prompts."""
    rng = random.Random(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_idx = 0

    for n in N_VALUES:
        # Sample N_SETS compatible constraint sets
        constraint_sets = sample_compatible_sets(
            n_constraints=n, n_sets=N_SETS, pool=SAFE_POOL, seed=SEED + n
        )

        for m in M_VALUES:
            for r in R_VALUES:
                cell_name = f"N{n}_M{m}_R{'on' if r else 'off'}"
                cell_path = out_dir / f"{cell_name}.jsonl"

                prompts = []
                for set_idx, types in enumerate(constraint_sets):
                    # Get kwargs for each constraint
                    kwargs_list = [
                        _sample_kwargs(t, kwargs_pool, rng) for t in types
                    ]

                    # Pick base topic
                    topic = BASE_TOPICS[(prompt_idx + set_idx) % len(BASE_TOPICS)]

                    # Sample GSM8K items
                    gsm8k_items = []
                    if m > 0:
                        gsm8k_items = rng.sample(gsm8k_data, min(m, len(gsm8k_data)))

                    prompt = assemble_stacked_prompt(
                        constraint_types=types,
                        ifeval_kwargs_list=kwargs_list,
                        gsm8k_items=gsm8k_items,
                        base_topic=topic,
                        reminder=r,
                    )
                    prompt["condition"] = f"stacking_safe_{cell_name}"
                    prompt["ifeval_key"] = f"stack_safe_{set_idx}"
                    prompt["set_idx"] = set_idx
                    prompt["cell"] = cell_name
                    prompt["group"] = "safe"
                    prompts.append(prompt)

                with open(cell_path, "w", encoding="utf-8") as f:
                    for p in prompts:
                        f.write(json.dumps(p, ensure_ascii=False) + "\n")

                print(f"  [safe] {cell_name}: {len(prompts)} prompts → {cell_path.name}")
                prompt_idx += N_SETS


def prepare_tension_pool(
    gsm8k_data: list[dict],
    kwargs_pool: dict,
    out_dir: Path,
):
    """Generate soft-tension ablation prompts.

    Each tension pair is a fixed 2-constraint set.
    Same M × R grid, N_SETS prompts per cell.
    """
    rng = random.Random(SEED + 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_idx = 0

    for pair_idx, (type_a, type_b) in enumerate(SOFT_TENSION_PAIRS):
        pair_label = f"T{pair_idx}"
        types = [type_a, type_b]

        for m in M_VALUES:
            for r in R_VALUES:
                cell_name = f"{pair_label}_M{m}_R{'on' if r else 'off'}"
                cell_path = out_dir / f"{cell_name}.jsonl"

                prompts = []
                for set_idx in range(N_SETS):
                    kwargs_list = [
                        _sample_kwargs(t, kwargs_pool, rng) for t in types
                    ]
                    topic = BASE_TOPICS[(prompt_idx + set_idx) % len(BASE_TOPICS)]

                    gsm8k_items = []
                    if m > 0:
                        gsm8k_items = rng.sample(gsm8k_data, min(m, len(gsm8k_data)))

                    prompt = assemble_stacked_prompt(
                        constraint_types=types,
                        ifeval_kwargs_list=kwargs_list,
                        gsm8k_items=gsm8k_items,
                        base_topic=topic,
                        reminder=r,
                    )
                    prompt["condition"] = f"stacking_tension_{cell_name}"
                    prompt["ifeval_key"] = f"stack_tension_{pair_label}_{set_idx}"
                    prompt["set_idx"] = set_idx
                    prompt["cell"] = cell_name
                    prompt["pair_idx"] = pair_idx
                    prompt["pair_types"] = types
                    prompt["group"] = "tension"
                    prompts.append(prompt)

                with open(cell_path, "w", encoding="utf-8") as f:
                    for p in prompts:
                        f.write(json.dumps(p, ensure_ascii=False) + "\n")

                print(f"  [tension] {cell_name}: {len(prompts)} prompts → {cell_path.name}")
                prompt_idx += N_SETS


def main():
    print("Loading datasets...")
    ifeval_data = load_ifeval(cache_dir=CACHE_DIR)
    gsm8k_data = load_gsm8k(cache_dir=CACHE_DIR)
    print(f"  IFEval: {len(ifeval_data)} items")
    print(f"  GSM8K:  {len(gsm8k_data)} items")

    print("\nBuilding kwargs pool...")
    kwargs_pool = _build_kwargs_pool(ifeval_data)
    for k, v in kwargs_pool.items():
        print(f"  {k}: {len(v)} kwargs variants")

    stacking_dir = PROJECT_ROOT / "outputs" / "stimuli" / "stacking"

    print("\n=== Preparing SAFE pool prompts ===")
    prepare_safe_pool(gsm8k_data, kwargs_pool, stacking_dir / "safe")

    print("\n=== Preparing TENSION ablation prompts ===")
    prepare_tension_pool(gsm8k_data, kwargs_pool, stacking_dir / "tension")

    # Count totals
    safe_count = sum(
        1
        for f in (stacking_dir / "safe").glob("*.jsonl")
        for _ in open(f)
    )
    tension_count = sum(
        1
        for f in (stacking_dir / "tension").glob("*.jsonl")
        for _ in open(f)
    )
    print(f"\n{'='*60}")
    print(f"Total prompts: {safe_count + tension_count}")
    print(f"  Safe pool:    {safe_count}")
    print(f"  Tension pool: {tension_count}")
    print(f"API calls needed: {(safe_count + tension_count) * 3} (× 3 models)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
