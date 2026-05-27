"""Analyze V2 natural embedding results — the key C0 vs V2 comparison."""
import json, sys, glob
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def compute_compliance(model: str, condition: str) -> dict:
    """Compute strict compliance for a model/condition across all runs."""
    total = 0
    passed = 0
    by_type = defaultdict(lambda: {"total": 0, "passed": 0})
    for run in [1, 2, 3]:
        path = Path(f"outputs/evaluations/{model}/{condition}_run{run}_eval.jsonl")
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                s = rec.get("ifeval_strict")
                iid = rec.get("instruction_id")
                if s is not None and iid:
                    total += 1
                    by_type[iid]["total"] += 1
                    if s:
                        passed += 1
                        by_type[iid]["passed"] += 1
    rate = passed / total if total else 0
    return {"rate": rate, "passed": passed, "total": total, "by_type": dict(by_type)}


models = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]
nat_conditions = ["C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]

# ══════════════════════════════════════════════════════════
print("=" * 75)
print("V2 EXPERIMENT RESULTS: C0 (Baseline) vs Natural Embedding Conditions")
print("=" * 75)
print("\nThe KEY comparison: Same IFEval prompt format, only added distraction")
print()

for model in models:
    c0 = compute_compliance(model, "C0")
    print(f"{'─' * 75}")
    print(f"  {model}")
    print(f"{'─' * 75}")
    print(f"  {'Condition':<15} {'Compliance':>12} {'N':>6}  {'Delta vs C0':>12}")
    print(f"  {'C0 (baseline)':<15} {c0['rate']:>11.1%} {c0['total']:>6}")

    for cond in nat_conditions:
        cx = compute_compliance(model, cond)
        delta = cx["rate"] - c0["rate"]
        arrow = "↓ FORGETTING" if delta < -0.02 else ("↑" if delta > 0.02 else "≈")
        print(f"  {cond:<15} {cx['rate']:>11.1%} {cx['total']:>6}  {delta:>+11.1%}  {arrow}")
    print()

# ══════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("V1 (Highlighted) vs V2 (Natural) — Same Distraction, Different Framing")
print("=" * 75)
print()

v1_conditions = ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]
for model in models:
    print(f"  {model}:")
    print(f"  {'Condition':<10} {'V1 (Highlighted)':>18} {'V2 (Natural)':>15} {'Difference':>12}")
    for v1, v2 in zip(v1_conditions, nat_conditions):
        r1 = compute_compliance(model, v1)
        r2 = compute_compliance(model, v2)
        diff = r2["rate"] - r1["rate"]
        print(f"  {v1:<10} {r1['rate']:>17.1%} {r2['rate']:>14.1%} {diff:>+11.1%}")
    print()

# ══════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("PER-INSTRUCTION-TYPE ANALYSIS: C0 vs C4-1-nat (high distraction)")
print("=" * 75)

for model in models:
    c0 = compute_compliance(model, "C0")
    c4nat = compute_compliance(model, "C4-1-nat")
    print(f"\n  {model}:")
    print(f"  {'Instruction Type':<45} {'C0':>6} {'C4-1-nat':>9} {'Delta':>7}")

    all_types = sorted(set(list(c0["by_type"].keys()) + list(c4nat["by_type"].keys())))
    for iid in all_types:
        c0t = c0["by_type"].get(iid, {"total": 0, "passed": 0})
        c4t = c4nat["by_type"].get(iid, {"total": 0, "passed": 0})
        r0 = c0t["passed"] / c0t["total"] if c0t["total"] else 0
        r4 = c4t["passed"] / c4t["total"] if c4t["total"] else 0
        delta = r4 - r0
        marker = " ← DROP" if delta < -0.05 else (" ← RISE" if delta > 0.05 else "")
        short = iid.split(":")[-1]
        print(f"  {short:<45} {r0:>5.0%} {r4:>8.0%} {delta:>+6.0%}{marker}")
