"""Step 8: Comprehensive statistical tests for the paper.

Computes:
  - Per-run compliance rates (for error bars)
  - Bootstrap 95% CIs for each model x condition
  - Cohen's h effect sizes (baseline vs each condition)
  - McNemar's test p-values (paired binary: same IFEval items)
  - Summary table for LaTeX

Usage:
    python scripts/08_statistical_tests.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.analysis.statistics import bootstrap_ci, cohens_h, mcnemar_test

MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]
MODEL_LABELS = {"o4-mini": "o4-mini", "deepseek-v3.1": "DeepSeek", "llama-3.3-70b": "Llama"}

# Natural embedding conditions (paper's main results)
NAT_CONDITIONS = ["C0", "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]
NAT_LABELS = {
    "C0": "Baseline",
    "C2-nat": "+TriviaQA",
    "C3-nat": "+MMLU",
    "C4-1-nat": "+GSM8K",
    "C4-3-nat": "+3xGSM8K",
    "C4-5-nat": "+5xGSM8K",
    "C5-nat": "+CNN/DM",
}

# Reminder conditions
REM_CONDITIONS = ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]
REM_LABELS = {
    "C2": "+TriviaQA",
    "C3": "+MMLU",
    "C4-1": "+GSM8K",
    "C4-3": "+3xGSM8K",
    "C4-5": "+5xGSM8K",
    "C5": "+CNN/DM",
}

EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluations"
OUT_DIR = PROJECT_ROOT / "outputs" / "analysis" / "stats"


def load_eval_file(model, condition, run):
    """Load a single evaluation JSONL file."""
    path = EVAL_DIR / model / f"{condition}_run{run}_eval.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def get_per_run_compliance(model, condition):
    """Return per-run strict compliance rates."""
    rates = []
    for run in [1, 2, 3]:
        records = load_eval_file(model, condition, run)
        valid = [r for r in records if r.get("ifeval_strict") is not None]
        if valid:
            passed = sum(1 for r in valid if r["ifeval_strict"])
            rates.append(passed / len(valid))
    return rates


def get_pooled_binary(model, condition):
    """Return pooled binary array across all runs."""
    results = []
    for run in [1, 2, 3]:
        records = load_eval_file(model, condition, run)
        for r in records:
            if r.get("ifeval_strict") is not None:
                results.append(int(r["ifeval_strict"]))
    return np.array(results)


def get_paired_binary(model, cond_a, cond_b):
    """Return paired binary arrays for McNemar's test.
    
    Matches records by ifeval_key within each run.
    """
    a_results = {}
    b_results = {}
    for run in [1, 2, 3]:
        for r in load_eval_file(model, cond_a, run):
            key = (run, r.get("ifeval_key", r.get("prompt_id", "")))
            if r.get("ifeval_strict") is not None:
                a_results[key] = int(r["ifeval_strict"])
        for r in load_eval_file(model, cond_b, run):
            key = (run, r.get("ifeval_key", r.get("prompt_id", "")))
            if r.get("ifeval_strict") is not None:
                b_results[key] = int(r["ifeval_strict"])

    common_keys = sorted(set(a_results) & set(b_results))
    if not common_keys:
        return np.array([]), np.array([])
    a = np.array([a_results[k] for k in common_keys])
    b = np.array([b_results[k] for k in common_keys])
    return a, b


def significance_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "n.s."


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Per-run compliance rates (for figure error bars) ──
    print("=" * 60)
    print("1. PER-RUN COMPLIANCE RATES")
    print("=" * 60)

    per_run_data = {}
    for model in MODELS:
        per_run_data[model] = {}
        for cond in NAT_CONDITIONS + REM_CONDITIONS:
            rates = get_per_run_compliance(model, cond)
            per_run_data[model][cond] = rates
            if rates:
                mean = np.mean(rates) * 100
                std = np.std(rates, ddof=1) * 100 if len(rates) > 1 else 0
                print(f"  {MODEL_LABELS[model]:10s} {cond:10s}: {mean:.1f}% +/- {std:.1f}% (runs: {[f'{r*100:.1f}' for r in rates]})")

    # Save per-run data as CSV
    rows = []
    for model in MODELS:
        for cond in NAT_CONDITIONS + REM_CONDITIONS:
            rates = per_run_data[model].get(cond, [])
            for i, r in enumerate(rates):
                rows.append({"model": model, "condition": cond, "run": i + 1, "compliance": r})
    pd.DataFrame(rows).to_csv(OUT_DIR / "per_run_compliance.csv", index=False)

    # ── 2. Bootstrap 95% CIs ──
    print("\n" + "=" * 60)
    print("2. BOOTSTRAP 95% CIs (pooled across runs)")
    print("=" * 60)

    ci_rows = []
    for model in MODELS:
        for cond in NAT_CONDITIONS:
            data = get_pooled_binary(model, cond)
            if len(data) > 0:
                mean = data.mean()
                ci_lo, ci_hi = bootstrap_ci(data, n_bootstrap=10000)
                label = NAT_LABELS.get(cond, cond)
                print(f"  {MODEL_LABELS[model]:10s} {label:12s}: {mean*100:.1f}% [{ci_lo*100:.1f}, {ci_hi*100:.1f}]")
                ci_rows.append({
                    "model": model, "condition": cond, "label": label,
                    "mean": mean * 100, "ci_lo": ci_lo * 100, "ci_hi": ci_hi * 100,
                    "n": len(data)
                })
    pd.DataFrame(ci_rows).to_csv(OUT_DIR / "bootstrap_cis.csv", index=False)

    # ── 3. Cohen's h effect sizes ──
    print("\n" + "=" * 60)
    print("3. COHEN'S h EFFECT SIZES (Baseline vs Natural conditions)")
    print("=" * 60)
    print(f"  {'Model':10s} {'Condition':12s} {'Baseline':>8s} {'Cond':>8s} {'h':>8s} {'Size':>10s}")
    print("  " + "-" * 56)

    h_rows = []
    for model in MODELS:
        c0_data = get_pooled_binary(model, "C0")
        p0 = c0_data.mean()
        for cond in NAT_CONDITIONS[1:]:  # skip C0
            cx_data = get_pooled_binary(model, cond)
            px = cx_data.mean()
            h = cohens_h(p0, px)
            size = "large" if abs(h) >= 0.8 else "medium" if abs(h) >= 0.5 else "small" if abs(h) >= 0.2 else "negligible"
            label = NAT_LABELS.get(cond, cond)
            print(f"  {MODEL_LABELS[model]:10s} {label:12s} {p0*100:7.1f}% {px*100:7.1f}% {h:8.3f} {size:>10s}")
            h_rows.append({
                "model": model, "condition": cond, "label": label,
                "baseline": p0 * 100, "cond_rate": px * 100, "cohens_h": h, "effect_size": size
            })
    pd.DataFrame(h_rows).to_csv(OUT_DIR / "cohens_h.csv", index=False)

    # ── 4. McNemar's test (paired binary) ──
    print("\n" + "=" * 60)
    print("4. McNEMAR'S TEST (Baseline vs Natural conditions, paired)")
    print("=" * 60)
    print(f"  {'Model':10s} {'Condition':12s} {'b (1->0)':>8s} {'c (0->1)':>8s} {'p-value':>10s} {'Sig':>6s}")
    print("  " + "-" * 56)

    mcnemar_rows = []
    for model in MODELS:
        for cond in NAT_CONDITIONS[1:]:
            a, b = get_paired_binary(model, "C0", cond)
            if len(a) > 0:
                n_b = int(np.sum(a & ~b))  # was correct, now wrong (forgetting)
                n_c = int(np.sum(~a & b))  # was wrong, now correct
                p_val = mcnemar_test(a.astype(bool), b.astype(bool))
                sig = significance_stars(p_val)
                label = NAT_LABELS.get(cond, cond)
                print(f"  {MODEL_LABELS[model]:10s} {label:12s} {n_b:8d} {n_c:8d} {p_val:10.4f} {sig:>6s}")
                mcnemar_rows.append({
                    "model": model, "condition": cond, "label": label,
                    "b_forgot": n_b, "c_gained": n_c, "p_value": p_val, "sig": sig
                })
    pd.DataFrame(mcnemar_rows).to_csv(OUT_DIR / "mcnemar_tests.csv", index=False)

    # ── 5. McNemar's test: Natural vs Reminder (paired) ──
    print("\n" + "=" * 60)
    print("5. McNEMAR'S TEST (Natural vs Reminder, paired)")
    print("=" * 60)
    print(f"  {'Model':10s} {'Task':12s} {'Nat%':>6s} {'Rem%':>6s} {'p-value':>10s} {'Sig':>6s}")
    print("  " + "-" * 50)

    nat_rem_pairs = [
        ("C2-nat", "C2"), ("C3-nat", "C3"), ("C4-1-nat", "C4-1"),
        ("C4-3-nat", "C4-3"), ("C4-5-nat", "C4-5"), ("C5-nat", "C5"),
    ]
    reminder_rows = []
    for model in MODELS:
        for nat, rem in nat_rem_pairs:
            a, b = get_paired_binary(model, nat, rem)
            if len(a) > 0:
                nat_rate = a.mean() * 100
                rem_rate = b.mean() * 100
                p_val = mcnemar_test(a.astype(bool), b.astype(bool))
                sig = significance_stars(p_val)
                label = NAT_LABELS.get(nat, nat)
                print(f"  {MODEL_LABELS[model]:10s} {label:12s} {nat_rate:5.1f}% {rem_rate:5.1f}% {p_val:10.4f} {sig:>6s}")
                reminder_rows.append({
                    "model": model, "nat_cond": nat, "rem_cond": rem,
                    "label": label, "nat_rate": nat_rate, "rem_rate": rem_rate,
                    "p_value": p_val, "sig": sig
                })
    pd.DataFrame(reminder_rows).to_csv(OUT_DIR / "mcnemar_nat_vs_rem.csv", index=False)

    # ── 6. Summary table for LaTeX ──
    print("\n" + "=" * 60)
    print("6. SUMMARY FOR LATEX")
    print("=" * 60)

    print("\nNatural embedding: Compliance (95% CI) [Cohen's h] McNemar p")
    for model in MODELS:
        c0_data = get_pooled_binary(model, "C0")
        p0 = c0_data.mean()
        c0_ci = bootstrap_ci(c0_data)
        print(f"\n  {MODEL_LABELS[model]}:")
        print(f"    Baseline: {p0*100:.1f}% [{c0_ci[0]*100:.1f}, {c0_ci[1]*100:.1f}]")
        for cond in NAT_CONDITIONS[1:]:
            cx_data = get_pooled_binary(model, cond)
            px = cx_data.mean()
            cx_ci = bootstrap_ci(cx_data)
            h = cohens_h(p0, px)
            a, b = get_paired_binary(model, "C0", cond)
            p_val = mcnemar_test(a.astype(bool), b.astype(bool)) if len(a) > 0 else float("nan")
            sig = significance_stars(p_val)
            label = NAT_LABELS.get(cond, cond)
            delta = (p0 - px) * 100
            print(f"    {label:12s}: {px*100:.1f}% [{cx_ci[0]*100:.1f}, {cx_ci[1]*100:.1f}]  "
                  f"Delta={delta:+.1f}pp  h={h:.3f}  p={p_val:.4f} {sig}")

    print(f"\nAll results saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
