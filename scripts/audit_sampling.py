"""Audit IFEval sampling: how many samples per instruction type, per condition, per run."""
import json
from collections import Counter
from pathlib import Path

# Check: same 90 IFEval samples across all 3 runs?
keys_per_run = {}
for run in [1, 2, 3]:
    with open(f"outputs/stimuli/run_{run}/ifeval_samples.jsonl", "r", encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    keys_per_run[run] = [i["ifeval_key"] for i in items]

print("Same IFEval pool across runs?", keys_per_run[1] == keys_per_run[2] == keys_per_run[3])
print()

# Per condition per run
all_conditions = [
    "C0", "C2", "C3", "C4-1", "C4-3", "C4-5", "C5",
    "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat",
]

header = f"{'Condition':<14} {'Run':>4} {'Total':>6} {'#Types':>7} {'Per-type dist':>20}"
print(header)
print("-" * len(header))

for cond in all_conditions:
    for run in [1, 2, 3]:
        path = f"outputs/stimuli/run_{run}/prompts/{cond}.jsonl"
        try:
            with open(path, "r", encoding="utf-8") as f:
                items = [json.loads(l) for l in f if l.strip()]
        except FileNotFoundError:
            continue
        types = Counter(i.get("instruction_id") for i in items if i.get("instruction_id"))
        n_types = len(types)
        counts = sorted(types.values())
        dist = f"{min(counts)}-{max(counts)} each" if counts else "0"
        if min(counts) == max(counts):
            dist = f"{min(counts)} each"
        total = sum(counts)
        print(f"{cond:<14} {run:>4} {total:>6} {n_types:>7} {dist:>20}")
    print()

# Summary across all 3 runs combined
print("\n" + "=" * 70)
print("TOTAL SAMPLES PER TYPE ACROSS 3 RUNS (what each model actually sees)")
print("=" * 70)

for cond in all_conditions:
    types_all = Counter()
    total_prompts = 0
    for run in [1, 2, 3]:
        path = f"outputs/stimuli/run_{run}/prompts/{cond}.jsonl"
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        iid = rec.get("instruction_id")
                        if iid:
                            types_all[iid] += 1
                            total_prompts += 1
        except FileNotFoundError:
            pass

    if not types_all:
        continue

    n_types = len(types_all)
    counts = sorted(types_all.values())
    print(f"\n{cond}: {total_prompts} total, {n_types} types")
    if n_types <= 5:
        # Show which types if only a few
        for t, c in sorted(types_all.items(), key=lambda x: -x[1]):
            print(f"  {t.split(':')[-1]:<40} {c}")
    else:
        print(f"  {min(counts)} to {max(counts)} samples per type (balanced = {min(counts) == max(counts)})")

# Key question answered
print("\n" + "=" * 70)
print("ANSWER: SYSTEMATIC, NOT RANDOM")
print("=" * 70)
print("""
The sampling is STRATIFIED (systematic), not random:

1. sample_ifeval() picks exactly 6 items per instruction type from 541 IFEval items
2. It prefers single-instruction prompts (cleaner experimental design)
3. It avoids reusing the same IFEval prompt for multiple types
4. The IFEval pool is FIXED across all 3 runs (seed=42 always)
5. C0/C2/C3/C4-1/C2-nat/C3-nat/C4-1-nat all use all 90 samples → 6 per type per run → 18 per type total
6. C4-3/C4-5 (V1) used sequential slicing → only 3-5 types (BUG)
7. C4-3-nat/C4-5-nat (V2) use stratified subsampling → all 15 types (FIXED)

Per model, per condition (e.g. C4-1-nat):
  = 90 prompts/run × 3 runs = 270 prompts total
  = 18 prompts per instruction type (6 per run × 3 runs)
  = Same 90 IFEval items in every run, but paired with DIFFERENT benchmark items
""")
