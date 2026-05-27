"""Generate all V2 figures and tables for the natural embedding experiment.

Usage:
    python scripts/06_export_v2.py

Generates:
- Fig 6: V2 forgetting curves (cognitive load gradient)
- Fig 7: V2 length scaling
- Fig 8: V1 vs V2 comparison (instruction salience effect)
- Fig 9: V2 instruction-type vulnerability heatmap
- Fig 10: V2 per-type C0 vs C4-1-nat paired bar chart
- Table: V2 full compliance matrix (CSV + LaTeX)
- Table: V2 forgetting deltas (CSV + LaTeX)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
})

MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]
MODEL_COLORS = {"o4-mini": "#e74c3c", "deepseek-v3.1": "#3498db", "llama-3.3-70b": "#2ecc71"}
MODEL_MARKERS = {"o4-mini": "D", "deepseek-v3.1": "o", "llama-3.3-70b": "s"}


# ═══════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════

def load_compliance(model: str, condition: str) -> dict:
    """Load strict compliance for a model/condition across all runs."""
    total = 0
    passed = 0
    by_type = defaultdict(lambda: {"total": 0, "passed": 0})
    for run in [1, 2, 3]:
        path = PROJECT_ROOT / f"outputs/evaluations/{model}/{condition}_run{run}_eval.jsonl"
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
    rate = passed / total if total else float("nan")
    return {"rate": rate, "passed": passed, "total": total, "by_type": dict(by_type)}


def type_rate(by_type: dict, iid: str) -> float:
    d = by_type.get(iid, {"total": 0, "passed": 0})
    return d["passed"] / d["total"] if d["total"] else float("nan")


# ═══════════════════════════════════════════════════════════════
# Figure 6: V2 Forgetting Curves (cognitive load gradient)
# ═══════════════════════════════════════════════════════════════

def fig6_v2_forgetting_curves(output_dir: Path):
    conditions = ["C0", "C2-nat", "C3-nat", "C4-1-nat"]
    labels = ["None\n(Baseline)", "TriviaQA\n(Low)", "MMLU\n(Medium)", "GSM8K\n(High)"]

    fig, ax = plt.subplots(figsize=(8, 5))
    for model in MODELS:
        rates = [load_compliance(model, c)["rate"] for c in conditions]
        ax.plot(range(len(rates)), rates, marker=MODEL_MARKERS[model],
                color=MODEL_COLORS[model], label=model, linewidth=2.5, markersize=8)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Distraction Type (Cognitive Load)")
    ax.set_ylabel("IFEval Compliance Rate")
    ax.set_title("V2: Forgetting Curves — Natural Embedding")
    ax.set_ylim(0.55, 1.0)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0.89, color="gray", linestyle="--", alpha=0.4, label="_C0 avg")

    fig.tight_layout()
    fig.savefig(output_dir / "fig6_v2_forgetting_curves.png")
    fig.savefig(output_dir / "fig6_v2_forgetting_curves.pdf")
    plt.close(fig)
    print(f"  Saved fig6_v2_forgetting_curves")


# ═══════════════════════════════════════════════════════════════
# Figure 7: V2 Length Scaling
# ═══════════════════════════════════════════════════════════════

def fig7_v2_length_scaling(output_dir: Path):
    conditions = ["C0", "C4-1-nat", "C4-3-nat", "C4-5-nat"]
    labels = ["0\n(Baseline)", "1", "3", "5"]

    fig, ax = plt.subplots(figsize=(7, 5))
    for model in MODELS:
        rates = [load_compliance(model, c)["rate"] for c in conditions]
        ax.plot(range(len(rates)), rates, marker=MODEL_MARKERS[model],
                color=MODEL_COLORS[model], label=model, linewidth=2.5, markersize=8)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Number of Chained GSM8K Problems")
    ax.set_ylabel("IFEval Compliance Rate")
    ax.set_title("V2: Length-Scaling Forgetting — Natural Embedding")
    ax.set_ylim(0.55, 1.0)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "fig7_v2_length_scaling.png")
    fig.savefig(output_dir / "fig7_v2_length_scaling.pdf")
    plt.close(fig)
    print(f"  Saved fig7_v2_length_scaling")


# ═══════════════════════════════════════════════════════════════
# Figure 8: V1 vs V2 Comparison (Instruction Salience Effect)
# ═══════════════════════════════════════════════════════════════

def fig8_v1_vs_v2_comparison(output_dir: Path):
    v1_conditions = ["C0", "C2", "C3", "C4-1"]
    v2_conditions = ["C0", "C2-nat", "C3-nat", "C4-1-nat"]
    x_labels = ["None\n(Baseline)", "TriviaQA\n(Low)", "MMLU\n(Medium)", "GSM8K\n(High)"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        v1_rates = [load_compliance(model, c)["rate"] for c in v1_conditions]
        v2_rates = [load_compliance(model, c)["rate"] for c in v2_conditions]

        ax.plot(range(len(v1_rates)), v1_rates, marker="^", color="#e67e22",
                linewidth=2.5, markersize=8, label="V1: Highlighted", linestyle="--")
        ax.plot(range(len(v2_rates)), v2_rates, marker="o", color="#2980b9",
                linewidth=2.5, markersize=8, label="V2: Natural")

        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_title(model, fontsize=12, fontweight="bold")
        ax.set_ylim(0.55, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="lower left")
        if idx == 0:
            ax.set_ylabel("IFEval Compliance Rate")

    fig.suptitle("Instruction Salience Effect: Highlighted (V1) vs Natural (V2)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "fig8_v1_vs_v2_comparison.png", bbox_inches="tight")
    fig.savefig(output_dir / "fig8_v1_vs_v2_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig8_v1_vs_v2_comparison")


# ═══════════════════════════════════════════════════════════════
# Figure 9: V2 Vulnerability Heatmap (C0 vs C4-1-nat per type)
# ═══════════════════════════════════════════════════════════════

def fig9_v2_vulnerability_heatmap(output_dir: Path):
    # Get all instruction types
    sample = load_compliance(MODELS[0], "C0")
    all_types = sorted(sample["by_type"].keys())
    short_labels = [t.split(":")[-1] for t in all_types]

    # Build delta matrix: rows=models, cols=instruction types
    matrix = []
    for model in MODELS:
        c0 = load_compliance(model, "C0")
        c4 = load_compliance(model, "C4-1-nat")
        row = []
        for iid in all_types:
            r0 = type_rate(c0["by_type"], iid)
            r4 = type_rate(c4["by_type"], iid)
            delta = r0 - r4  # positive = forgetting
            row.append(delta if not np.isnan(delta) else 0)
        matrix.append(row)

    delta_df = pd.DataFrame(matrix, index=MODELS, columns=short_labels)

    fig, ax = plt.subplots(figsize=(16, 4.5))
    sns.heatmap(
        delta_df, annot=True, fmt=".0%", cmap="RdYlGn_r", center=0,
        ax=ax, vmin=-0.1, vmax=0.55, linewidths=0.5,
        cbar_kws={"label": "Forgetting Δ (C0 − C4-1-nat)"}
    )
    ax.set_title("V2: Instruction-Type Vulnerability (Forgetting Delta: C0 − C4-1-nat)")
    ax.set_xlabel("Instruction Type")
    ax.set_ylabel("Model")

    fig.tight_layout()
    fig.savefig(output_dir / "fig9_v2_vulnerability_heatmap.png")
    fig.savefig(output_dir / "fig9_v2_vulnerability_heatmap.pdf")
    plt.close(fig)
    print(f"  Saved fig9_v2_vulnerability_heatmap")


# ═══════════════════════════════════════════════════════════════
# Figure 10: Paired Bar Chart — C0 vs C4-1-nat per type (all models)
# ═══════════════════════════════════════════════════════════════

def fig10_paired_bars(output_dir: Path):
    sample = load_compliance(MODELS[0], "C0")
    all_types = sorted(sample["by_type"].keys())
    short_labels = [t.split(":")[-1].replace("_", "\n") for t in all_types]

    fig, axes = plt.subplots(3, 1, figsize=(14, 14), sharex=True)

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        c0 = load_compliance(model, "C0")
        c4 = load_compliance(model, "C4-1-nat")

        r0 = [type_rate(c0["by_type"], t) for t in all_types]
        r4 = [type_rate(c4["by_type"], t) for t in all_types]

        x = np.arange(len(all_types))
        width = 0.35

        bars1 = ax.bar(x - width / 2, r0, width, label="C0 (Baseline)", color="#3498db", alpha=0.85)
        bars2 = ax.bar(x + width / 2, r4, width, label="C4-1-nat (+GSM8K)", color="#e74c3c", alpha=0.85)

        ax.set_ylabel("Compliance Rate")
        ax.set_title(model, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2, axis="y")
        ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.3)

        # Add delta labels on bars where drop > 5%
        for i, (v0, v4) in enumerate(zip(r0, r4)):
            if not np.isnan(v0) and not np.isnan(v4):
                delta = v0 - v4
                if delta > 0.05:
                    ax.annotate(f"-{delta:.0%}", xy=(i + width / 2, v4),
                                fontsize=7, color="red", ha="center", va="bottom")

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(short_labels, fontsize=8, rotation=45, ha="right")

    fig.suptitle("V2: Per-Instruction Compliance — C0 (Baseline) vs C4-1-nat (GSM8K Distraction)",
                 fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "fig10_v2_paired_bars.png", bbox_inches="tight")
    fig.savefig(output_dir / "fig10_v2_paired_bars.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig10_v2_paired_bars")


# ═══════════════════════════════════════════════════════════════
# Figure 11: Dual-task interference — V2
# ═══════════════════════════════════════════════════════════════

def fig11_v2_dual_task(output_dir: Path):
    """Compliance drop vs task accuracy for V2 conditions."""
    conditions_nat = ["C2-nat", "C3-nat", "C4-1-nat"]
    cond_labels = ["TriviaQA", "MMLU", "GSM8K"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        c0_rate = load_compliance(model, "C0")["rate"]

        comp_drops = []
        for cond in conditions_nat:
            cx = load_compliance(model, cond)
            comp_drops.append(c0_rate - cx["rate"])

        bars = ax.bar(range(len(cond_labels)), comp_drops, color=["#2ecc71", "#f39c12", "#e74c3c"],
                       alpha=0.85)
        ax.set_xticks(range(len(cond_labels)))
        ax.set_xticklabels(cond_labels)
        ax.set_title(model, fontsize=12, fontweight="bold")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.2, axis="y")

        # Add value labels
        for bar, val in zip(bars, comp_drops):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:+.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")

        if idx == 0:
            ax.set_ylabel("Forgetting Δ (C0 − Condition)")

    fig.suptitle("V2: Forgetting Delta by Distraction Type", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "fig11_v2_forgetting_bars.png", bbox_inches="tight")
    fig.savefig(output_dir / "fig11_v2_forgetting_bars.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved fig11_v2_forgetting_bars")


# ═══════════════════════════════════════════════════════════════
# Tables
# ═══════════════════════════════════════════════════════════════

def generate_tables(output_dir: Path):
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    nat_conditions = ["C0", "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]

    # Table: V2 Compliance Matrix
    rows = []
    for model in MODELS:
        row = {"model_id": model}
        for cond in nat_conditions:
            row[cond] = load_compliance(model, cond)["rate"]
        rows.append(row)
    compliance_df = pd.DataFrame(rows).set_index("model_id")
    compliance_df.to_csv(tables_dir / "v2_compliance_strict.csv")
    latex = compliance_df.to_latex(float_format=lambda x: f"{x:.3f}",
                                   caption="V2 Natural Embedding — IFEval Strict Compliance Rate")
    (tables_dir / "v2_table_compliance.tex").write_text(latex, encoding="utf-8")
    print(f"  Saved v2_compliance_strict.csv + .tex")

    # Table: V2 Forgetting Deltas
    delta_rows = []
    for model in MODELS:
        c0_rate = load_compliance(model, "C0")["rate"]
        row = {"model_id": model, "C0": c0_rate}
        for cond in nat_conditions[1:]:
            cx_rate = load_compliance(model, cond)["rate"]
            row[f"Δ_{cond}"] = c0_rate - cx_rate
            row[cond] = cx_rate
        delta_rows.append(row)
    delta_df = pd.DataFrame(delta_rows).set_index("model_id")
    delta_df.to_csv(tables_dir / "v2_forgetting_deltas.csv")
    latex = delta_df.to_latex(float_format=lambda x: f"{x:.3f}",
                               caption="V2 Natural Embedding — Forgetting Deltas")
    (tables_dir / "v2_table_deltas.tex").write_text(latex, encoding="utf-8")
    print(f"  Saved v2_forgetting_deltas.csv + .tex")

    # Table: V1 vs V2 comparison
    v1_conditions = ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]
    v2_conditions = ["C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]
    comp_rows = []
    for model in MODELS:
        row = {"model_id": model}
        for v1, v2 in zip(v1_conditions, v2_conditions):
            r1 = load_compliance(model, v1)["rate"]
            r2 = load_compliance(model, v2)["rate"]
            row[f"{v1}_V1"] = r1
            row[f"{v1}_V2"] = r2
            row[f"{v1}_diff"] = r2 - r1
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows).set_index("model_id")
    comp_df.to_csv(tables_dir / "v1_vs_v2_comparison.csv")
    print(f"  Saved v1_vs_v2_comparison.csv")

    # Table: Per-type vulnerability
    sample = load_compliance(MODELS[0], "C0")
    all_types = sorted(sample["by_type"].keys())
    type_rows = []
    for model in MODELS:
        c0 = load_compliance(model, "C0")
        c4 = load_compliance(model, "C4-1-nat")
        for iid in all_types:
            r0 = type_rate(c0["by_type"], iid)
            r4 = type_rate(c4["by_type"], iid)
            type_rows.append({
                "model_id": model,
                "instruction_type": iid.split(":")[-1],
                "C0": r0,
                "C4-1-nat": r4,
                "delta": r0 - r4,
            })
    type_df = pd.DataFrame(type_rows)
    type_df.to_csv(tables_dir / "v2_per_type_vulnerability.csv", index=False)
    print(f"  Saved v2_per_type_vulnerability.csv")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    output_dir = PROJECT_ROOT / "outputs" / "analysis"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Generating V2 figures...")
    fig6_v2_forgetting_curves(figures_dir)
    fig7_v2_length_scaling(figures_dir)
    fig8_v1_vs_v2_comparison(figures_dir)
    fig9_v2_vulnerability_heatmap(figures_dir)
    fig10_paired_bars(figures_dir)
    fig11_v2_dual_task(figures_dir)

    print("\nGenerating V2 tables...")
    generate_tables(output_dir)

    print(f"\nAll V2 exports saved to {output_dir}")


if __name__ == "__main__":
    main()
