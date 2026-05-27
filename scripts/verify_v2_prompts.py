"""Verify V2 natural prompts: format, type distribution, content checks."""
import json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

errors = []

# Check 1: Format verification — no IMPORTANT, no Remember
print("=" * 60)
print("CHECK 1: No explicit instruction highlighting in V2 prompts")
print("=" * 60)
for cond in ["C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]:
    for run in [1, 2, 3]:
        path = Path(f"outputs/stimuli/run_{run}/prompts/{cond}.jsonl")
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                rec = json.loads(line)
                msg = rec["messages"][1]["content"]
                if "IMPORTANT FORMATTING INSTRUCTION" in msg:
                    errors.append(f"{cond} run{run}[{i}]: contains IMPORTANT prefix!")
                if "Remember to follow ALL" in msg:
                    errors.append(f"{cond} run{run}[{i}]: contains reminder!")
                if "Additionally, please also complete the following:" not in msg:
                    errors.append(f"{cond} run{run}[{i}]: missing transition phrase!")

if errors:
    for e in errors:
        print(f"  FAIL: {e}")
else:
    print("  ALL PASS: No forbidden text found, transition present everywhere")

# Check 2: Type distribution for C4-3-nat and C4-5-nat
print("\n" + "=" * 60)
print("CHECK 2: Instruction type distribution (stratified sampling fix)")
print("=" * 60)
for cond in ["C4-3-nat", "C4-5-nat"]:
    types_all = Counter()
    for run in [1, 2, 3]:
        path = Path(f"outputs/stimuli/run_{run}/prompts/{cond}.jsonl")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                types_all[rec["instruction_id"]] += 1
    n_types = len(types_all)
    total = sum(types_all.values())
    print(f"\n  {cond}: {total} prompts, {n_types} instruction types")
    for t, c in sorted(types_all.items()):
        print(f"    {t}: {c}")
    
    # Compare with V1
    types_v1 = Counter()
    v1_cond = cond.replace("-nat", "")
    for run in [1, 2, 3]:
        path = Path(f"outputs/stimuli/run_{run}/prompts/{v1_cond}.jsonl")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                types_v1[rec["instruction_id"]] += 1
    print(f"  V1 {v1_cond} had {len(types_v1)} types (V2 has {n_types}) ← {'IMPROVED' if n_types > len(types_v1) else 'same'}")

# Check 3: Spot-check content
print("\n" + "=" * 60)
print("CHECK 3: Sample prompt content (first from each condition)")
print("=" * 60)
for cond in ["C2-nat", "C4-1-nat", "C4-3-nat"]:
    path = Path(f"outputs/stimuli/run_1/prompts/{cond}.jsonl")
    with open(path, "r", encoding="utf-8") as f:
        rec = json.loads(f.readline())
    msg = rec["messages"][1]["content"]
    print(f"\n{cond} [{rec['instruction_id']}]:")
    print(f"  {msg[:300]}...")

# Check 4: Counts match expected
print("\n" + "=" * 60)
print("CHECK 4: Prompt counts per condition")
print("=" * 60)
for cond in ["C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]:
    for run in [1, 2, 3]:
        path = Path(f"outputs/stimuli/run_{run}/prompts/{cond}.jsonl")
        with open(path, "r", encoding="utf-8") as f:
            count = sum(1 for l in f if l.strip())
        print(f"  {cond} run{run}: {count}")

total_v2 = sum(
    90 * 3 +  # C2-nat
    90 * 3 +  # C3-nat
    90 * 3 +  # C4-1-nat
    30 * 3 +  # C4-3-nat
    18 * 3 +  # C4-5-nat
    45 * 3    # C5-nat
    for _ in [0]
)
print(f"\nTotal V2 prompts: {total_v2} (× 3 models = {total_v2 * 3} API calls)")
