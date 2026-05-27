"""Step 4 – Stacking experiment: analyse evaluated results and generate report.

Computes:
  1. Per-constraint compliance C_i(N,M,R) — how often each constraint type passes
  2. Joint compliance J(N,M,R) — fraction where ALL N constraints pass
  3. GSM8K accuracy when M>0
  4. Reminder lift (R=on vs R=off)
  5. Soft-tension pair analysis
  6. Per-type vulnerability ranking under stacking stress

Outputs:
  outputs/analysis/stacking_analysis.md — full report
  outputs/analysis/figures/stacking_*.png — plots

Usage:
    python scripts/stacking_04_analyze.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

EVAL_ROOT = PROJECT_ROOT / "outputs" / "evaluations"
ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
FIGURES_DIR = ANALYSIS_DIR / "figures"

MODEL_NAMES = {
    "o4-mini": "o4-mini",
    "deepseek-v3.1": "DeepSeek-V3.1",
    "llama-3.3-70b": "Llama-3.3-70B",
}


def load_evaluated(model_id: str, group: str) -> list[dict]:
    """Load all evaluated results for a model/group."""
    results = []
    d = EVAL_ROOT / model_id / "stacking" / group
    if not d.exists():
        return results
    for f in sorted(d.glob("*.jsonl")):
        with open(f, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return results


def parse_cell(cell: str) -> dict:
    """Parse cell name like N2_M1_Ron → {n:2, m:1, r:True}."""
    parts = cell.split("_")
    n = int(parts[0][1:])
    m = int(parts[1][1:])
    r = parts[2] == "Ron"
    return {"n": n, "m": m, "r": r}


def compute_safe_metrics(results: list[dict]) -> dict:
    """Compute metrics for safe pool results, grouped by (N,M,R)."""
    cells = defaultdict(list)
    for r in results:
        cell = r.get("cell", "")
        if cell:
            cells[cell].append(r)

    metrics = {}
    for cell_name, items in sorted(cells.items()):
        params = parse_cell(cell_name)
        n, m, r = params["n"], params["m"], params["r"]

        # Joint compliance
        joint_strict = [
            i["ifeval_joint_strict"]
            for i in items
            if i.get("ifeval_joint_strict") is not None
        ]
        joint_loose = [
            i["ifeval_joint_loose"]
            for i in items
            if i.get("ifeval_joint_loose") is not None
        ]

        # Per-constraint compliance
        per_type_strict = defaultdict(list)
        for i in items:
            per_c = i.get("ifeval_per_constraint_strict", []) or []
            for c in per_c:
                if c and c.get("pass") is not None:
                    per_type_strict[c["type"]].append(c["pass"])

        # GSM8K
        gsm8k_correct = []
        if m > 0:
            for i in items:
                tc = i.get("task_correct")
                if tc is not None:
                    if isinstance(tc, list):
                        gsm8k_correct.extend(tc)
                    else:
                        gsm8k_correct.append(tc)

        metrics[cell_name] = {
            "n": n,
            "m": m,
            "r": r,
            "count": len(items),
            "joint_strict": np.mean(joint_strict) if joint_strict else None,
            "joint_loose": np.mean(joint_loose) if joint_loose else None,
            "per_type_strict": {
                t: np.mean(v) for t, v in per_type_strict.items()
            },
            "gsm8k_acc": np.mean(gsm8k_correct) if gsm8k_correct else None,
        }

    return metrics


def compute_tension_metrics(results: list[dict]) -> dict:
    """Compute metrics for soft-tension pairs."""
    cells = defaultdict(list)
    for r in results:
        cell = r.get("cell", "")
        if cell:
            cells[cell].append(r)

    metrics = {}
    for cell_name, items in sorted(cells.items()):
        # Parse tension cell: T0_M0_Roff
        parts = cell_name.split("_")
        pair_label = parts[0]  # T0, T1, ...
        m = int(parts[1][1:])
        r = parts[2] == "Ron"

        joint_strict = [
            i["ifeval_joint_strict"]
            for i in items
            if i.get("ifeval_joint_strict") is not None
        ]
        joint_loose = [
            i["ifeval_joint_loose"]
            for i in items
            if i.get("ifeval_joint_loose") is not None
        ]

        per_type_strict = defaultdict(list)
        for i in items:
            per_c = i.get("ifeval_per_constraint_strict", []) or []
            for c in per_c:
                if c and c.get("pass") is not None:
                    per_type_strict[c["type"]].append(c["pass"])

        pair_types = items[0].get("pair_types", []) if items else []

        gsm8k_correct = []
        if m > 0:
            for i in items:
                tc = i.get("task_correct")
                if tc is not None:
                    if isinstance(tc, list):
                        gsm8k_correct.extend(tc)
                    else:
                        gsm8k_correct.append(tc)

        metrics[cell_name] = {
            "pair_label": pair_label,
            "pair_types": pair_types,
            "m": m,
            "r": r,
            "count": len(items),
            "joint_strict": np.mean(joint_strict) if joint_strict else None,
            "joint_loose": np.mean(joint_loose) if joint_loose else None,
            "per_type_strict": {
                t: np.mean(v) for t, v in per_type_strict.items()
            },
            "gsm8k_acc": np.mean(gsm8k_correct) if gsm8k_correct else None,
        }

    return metrics


def fmt_pct(val) -> str:
    """Format a value as percentage or dash."""
    if val is None:
        return "—"
    return f"{val*100:.1f}%"


def generate_report(all_safe: dict, all_tension: dict) -> str:
    """Generate the full markdown analysis report."""
    lines = []
    lines.append("# Constraint Stacking Experiment — Analysis Report\n")
    lines.append(
        "This report presents results from a constraint-stacking experiment "
        "testing how LLM compliance degrades when multiple IFEval formatting "
        "constraints are combined in a single prompt, optionally with GSM8K "
        "cognitive load and trailing reminders.\n"
    )

    # ── Section 1: Safe Pool — Joint Compliance ──
    lines.append("## 1. Safe Pool — Joint Compliance\n")
    lines.append(
        "Joint compliance = fraction of responses that satisfy **all** N "
        "constraints simultaneously. Strict checking.\n"
    )

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        lines.append(f"### {model_name}\n")
        lines.append("| N | M | R | Count | Joint (strict) | Joint (loose) | GSM8K acc |")
        lines.append("|---|---|---|-------|----------------|---------------|-----------|")

        for cell_name in sorted(metrics.keys(), key=lambda c: (parse_cell(c)["n"], parse_cell(c)["m"], parse_cell(c)["r"])):
            m = metrics[cell_name]
            r_label = "on" if m["r"] else "off"
            lines.append(
                f"| {m['n']} | {m['m']} | {r_label} | {m['count']} | "
                f"{fmt_pct(m['joint_strict'])} | {fmt_pct(m['joint_loose'])} | "
                f"{fmt_pct(m['gsm8k_acc'])} |"
            )
        lines.append("")

    # ── Section 2: Compliance decay curve ──
    lines.append("## 2. Compliance Decay with Constraint Count (N)\n")
    lines.append(
        "Averaged across M and R settings. Shows how joint compliance "
        "changes as we stack more constraints.\n"
    )

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        lines.append(f"### {model_name}\n")
        by_n = defaultdict(list)
        for cell_name, m in metrics.items():
            if m["joint_strict"] is not None:
                by_n[m["n"]].append(m["joint_strict"])

        lines.append("| N | Mean joint (strict) | Min | Max |")
        lines.append("|---|---------------------|-----|-----|")
        for n in sorted(by_n.keys()):
            vals = by_n[n]
            lines.append(
                f"| {n} | {fmt_pct(np.mean(vals))} | "
                f"{fmt_pct(min(vals))} | {fmt_pct(max(vals))} |"
            )
        lines.append("")

    # ── Section 3: Cognitive load effect ──
    lines.append("## 3. Effect of Cognitive Load (M) on Joint Compliance\n")
    lines.append(
        "Averaged across N and R. Shows whether adding GSM8K problems "
        "hurts constraint compliance.\n"
    )

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        lines.append(f"### {model_name}\n")
        by_m = defaultdict(list)
        for cell_name, m in metrics.items():
            if m["joint_strict"] is not None:
                by_m[m["m"]].append(m["joint_strict"])

        lines.append("| M | Mean joint (strict) |")
        lines.append("|---|---------------------|")
        for m_val in sorted(by_m.keys()):
            vals = by_m[m_val]
            lines.append(f"| {m_val} | {fmt_pct(np.mean(vals))} |")
        lines.append("")

    # ── Section 4: Reminder effect ──
    lines.append("## 4. Reminder Effect\n")
    lines.append(
        "Does a trailing reminder ('Remember to follow all formatting "
        "instructions above.') improve joint compliance?\n"
    )

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        lines.append(f"### {model_name}\n")

        # Group by (N, M), compare R=off vs R=on
        paired = defaultdict(dict)
        for cell_name, m in metrics.items():
            key = (m["n"], m["m"])
            paired[key]["on" if m["r"] else "off"] = m["joint_strict"]

        lines.append("| N | M | R=off | R=on | Lift |")
        lines.append("|---|---|-------|------|------|")
        for (n, m_val) in sorted(paired.keys()):
            p = paired[(n, m_val)]
            off = p.get("off")
            on = p.get("on")
            if off is not None and on is not None:
                lift = on - off
                lines.append(
                    f"| {n} | {m_val} | {fmt_pct(off)} | {fmt_pct(on)} | "
                    f"{lift*100:+.1f}pp |"
                )
            else:
                lines.append(
                    f"| {n} | {m_val} | {fmt_pct(off)} | {fmt_pct(on)} | — |"
                )
        lines.append("")

    # ── Section 5: Per-type vulnerability under stacking ──
    lines.append("## 5. Per-Type Vulnerability Under Stacking\n")
    lines.append(
        "Per-constraint compliance for the safe pool, averaged across all "
        "cells where each type appears. Lower = more vulnerable to stacking.\n"
    )

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        lines.append(f"### {model_name}\n")

        # Aggregate per-type across all cells
        type_scores = defaultdict(list)
        for cell_name, m in metrics.items():
            for t, score in m.get("per_type_strict", {}).items():
                type_scores[t].append(score)

        lines.append("| Constraint type | Mean pass rate | Appearances |")
        lines.append("|-----------------|----------------|-------------|")
        for t in sorted(type_scores.keys(), key=lambda t: np.mean(type_scores[t])):
            vals = type_scores[t]
            lines.append(
                f"| `{t}` | {fmt_pct(np.mean(vals))} | {len(vals)} |"
            )
        lines.append("")

    # ── Section 6: Soft-tension ablation ──
    lines.append("## 6. Soft-Tension Pair Ablation\n")
    lines.append(
        "Joint compliance (strict, N=2) for each pre-defined soft-tension pair, "
        "compared across M and R settings.\n"
    )

    from promem.data.stacking import SOFT_TENSION_PAIRS

    pair_labels = {
        f"T{i}": f"`{a}` + `{b}`" for i, (a, b) in enumerate(SOFT_TENSION_PAIRS)
    }

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_tension.get(model_id, {})
        if not metrics:
            continue

        lines.append(f"### {model_name}\n")
        lines.append("| Pair | M | R | Joint (strict) | Joint (loose) | Per-type |")
        lines.append("|------|---|---|----------------|---------------|----------|")

        for cell_name in sorted(metrics.keys()):
            m = metrics[cell_name]
            pair_desc = pair_labels.get(m["pair_label"], m["pair_label"])
            r_label = "on" if m["r"] else "off"
            per_type_str = ", ".join(
                f"{t.split(':')[1]}={fmt_pct(v)}"
                for t, v in m.get("per_type_strict", {}).items()
            )
            lines.append(
                f"| {pair_desc} | {m['m']} | {r_label} | "
                f"{fmt_pct(m['joint_strict'])} | {fmt_pct(m['joint_loose'])} | "
                f"{per_type_str} |"
            )
        lines.append("")

    # ── Section 7: Tension vs Safe comparison ──
    lines.append("## 7. Tension vs Safe Comparison (N=2, Matched Cells)\n")
    lines.append(
        "Compares N=2 safe-pool joint compliance against each tension pair's "
        "joint compliance (same M, R) to quantify the tension penalty.\n"
    )

    for model_id, model_name in MODEL_NAMES.items():
        safe_m = all_safe.get(model_id, {})
        tension_m = all_tension.get(model_id, {})
        if not safe_m or not tension_m:
            continue

        lines.append(f"### {model_name}\n")

        # Find N=2 safe cells
        safe_n2 = {
            (m["m"], m["r"]): m["joint_strict"]
            for cell, m in safe_m.items()
            if m["n"] == 2
        }

        lines.append("| Pair | M | R | Safe N=2 | Tension | Δ |")
        lines.append("|------|---|---|----------|---------|---|")
        for cell_name in sorted(tension_m.keys()):
            tm = tension_m[cell_name]
            pair_desc = pair_labels.get(tm["pair_label"], tm["pair_label"])
            key = (tm["m"], tm["r"])
            safe_val = safe_n2.get(key)
            r_label = "on" if tm["r"] else "off"
            tension_val = tm["joint_strict"]
            if safe_val is not None and tension_val is not None:
                delta = tension_val - safe_val
                lines.append(
                    f"| {pair_desc} | {tm['m']} | {r_label} | "
                    f"{fmt_pct(safe_val)} | {fmt_pct(tension_val)} | "
                    f"{delta*100:+.1f}pp |"
                )
            else:
                lines.append(
                    f"| {pair_desc} | {tm['m']} | {r_label} | "
                    f"{fmt_pct(safe_val)} | {fmt_pct(tension_val)} | — |"
                )
        lines.append("")

    # ── Section 8: Cross-model comparison ──
    lines.append("## 8. Cross-Model Summary\n")
    lines.append(
        "Average joint compliance (strict) by N for the safe pool, "
        "across all models.\n"
    )

    lines.append("| N | " + " | ".join(MODEL_NAMES.values()) + " |")
    lines.append("|---| " + " | ".join("---" for _ in MODEL_NAMES) + " |")

    n_values = [1, 2, 3, 5]
    for n in n_values:
        row = [str(n)]
        for model_id in MODEL_NAMES:
            metrics = all_safe.get(model_id, {})
            vals = [
                m["joint_strict"]
                for m in metrics.values()
                if m["n"] == n and m["joint_strict"] is not None
            ]
            row.append(fmt_pct(np.mean(vals)) if vals else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # ── Section 9: Key findings ──
    lines.append("## 9. Key Findings\n")

    # Compute summary stats
    findings = []
    for model_id, model_name in MODEL_NAMES.items():
        safe_m = all_safe.get(model_id, {})
        if not safe_m:
            continue

        by_n = defaultdict(list)
        for m in safe_m.values():
            if m["joint_strict"] is not None:
                by_n[m["n"]].append(m["joint_strict"])

        if 1 in by_n and 5 in by_n:
            n1 = np.mean(by_n[1])
            n5 = np.mean(by_n[5])
            findings.append(
                f"- **{model_name}**: Joint compliance drops from "
                f"{fmt_pct(n1)} (N=1) to {fmt_pct(n5)} (N=5), "
                f"a {(n1-n5)*100:.1f}pp decline."
            )

        # Reminder effect
        on_vals = [
            m["joint_strict"] for m in safe_m.values()
            if m["r"] and m["joint_strict"] is not None
        ]
        off_vals = [
            m["joint_strict"] for m in safe_m.values()
            if not m["r"] and m["joint_strict"] is not None
        ]
        if on_vals and off_vals:
            lift = np.mean(on_vals) - np.mean(off_vals)
            findings.append(
                f"- **{model_name}** reminder lift: {lift*100:+.1f}pp average."
            )

    if findings:
        lines.extend(findings)
    else:
        lines.append("*No evaluated data found. Run the pipeline first.*")

    lines.append("")
    lines.append("---\n")
    lines.append("*Generated by `stacking_04_analyze.py`*\n")

    return "\n".join(lines)


def try_generate_plots(all_safe: dict):
    """Try to generate plots. Silently skip if matplotlib unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping plots")
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Plot 1: Joint compliance decay by N
    fig, ax = plt.subplots(figsize=(8, 5))
    n_values = [1, 2, 3, 5]

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        by_n = defaultdict(list)
        for m in metrics.values():
            if m["joint_strict"] is not None:
                by_n[m["n"]].append(m["joint_strict"])

        means = [np.mean(by_n.get(n, [0])) * 100 for n in n_values]
        ax.plot(n_values, means, "o-", label=model_name, linewidth=2, markersize=8)

    ax.set_xlabel("Number of constraints (N)", fontsize=12)
    ax.set_ylabel("Mean joint compliance (%)", fontsize=12)
    ax.set_title("Compliance Decay with Constraint Stacking", fontsize=14)
    ax.set_xticks(n_values)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stacking_decay_by_n.png", dpi=150)
    plt.close()
    print(f"  Saved stacking_decay_by_n.png")

    # Plot 2: Cognitive load effect
    fig, ax = plt.subplots(figsize=(8, 5))
    m_values = [0, 1, 3]

    for model_id, model_name in MODEL_NAMES.items():
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        by_m = defaultdict(list)
        for m in metrics.values():
            if m["joint_strict"] is not None:
                by_m[m["m"]].append(m["joint_strict"])

        means = [np.mean(by_m.get(mv, [0])) * 100 for mv in m_values]
        ax.plot(m_values, means, "s-", label=model_name, linewidth=2, markersize=8)

    ax.set_xlabel("Number of GSM8K problems (M)", fontsize=12)
    ax.set_ylabel("Mean joint compliance (%)", fontsize=12)
    ax.set_title("Effect of Cognitive Load on Constraint Compliance", fontsize=14)
    ax.set_xticks(m_values)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stacking_load_effect.png", dpi=150)
    plt.close()
    print(f"  Saved stacking_load_effect.png")

    # Plot 3: Reminder effect (grouped bar)
    fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(14, 5), sharey=True)
    if len(MODEL_NAMES) == 1:
        axes = [axes]

    for ax, (model_id, model_name) in zip(axes, MODEL_NAMES.items()):
        metrics = all_safe.get(model_id, {})
        if not metrics:
            continue

        by_n_r = defaultdict(lambda: defaultdict(list))
        for m in metrics.values():
            if m["joint_strict"] is not None:
                by_n_r[m["n"]][m["r"]].append(m["joint_strict"])

        x = np.arange(len(n_values))
        width = 0.35
        off_vals = [np.mean(by_n_r.get(n, {}).get(False, [0])) * 100 for n in n_values]
        on_vals = [np.mean(by_n_r.get(n, {}).get(True, [0])) * 100 for n in n_values]

        ax.bar(x - width / 2, off_vals, width, label="No reminder", color="#5b9bd5")
        ax.bar(x + width / 2, on_vals, width, label="Reminder", color="#ed7d31")
        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in n_values])
        ax.set_xlabel("N")
        ax.set_title(model_name)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Mean joint compliance (%)")
    fig.suptitle("Reminder Effect on Stacking Compliance", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stacking_reminder_effect.png", dpi=150)
    plt.close()
    print(f"  Saved stacking_reminder_effect.png")


def main():
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading evaluated data...")
    all_safe = {}
    all_tension = {}

    for model_id in MODEL_NAMES:
        safe_results = load_evaluated(model_id, "safe")
        tension_results = load_evaluated(model_id, "tension")

        if safe_results:
            all_safe[model_id] = compute_safe_metrics(safe_results)
            print(f"  {model_id} safe: {len(safe_results)} results, "
                  f"{len(all_safe[model_id])} cells")
        if tension_results:
            all_tension[model_id] = compute_tension_metrics(tension_results)
            print(f"  {model_id} tension: {len(tension_results)} results, "
                  f"{len(all_tension[model_id])} cells")

    if not all_safe and not all_tension:
        print("\nNo evaluated data found! Run the pipeline first:")
        print("  python scripts/stacking_01_prepare.py")
        print("  python scripts/stacking_02_run.py --all")
        print("  python scripts/stacking_03_evaluate.py")
        return

    print("\nGenerating report...")
    report = generate_report(all_safe, all_tension)
    report_path = ANALYSIS_DIR / "stacking_analysis.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"  Report: {report_path}")

    print("\nGenerating plots...")
    try_generate_plots(all_safe)

    print("\nDone!")


if __name__ == "__main__":
    main()
