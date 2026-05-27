"""Figure generation for the ProMem paper."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .metrics import compliance_rate, forgetting_delta, per_type_compliance


# Consistent style
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
})

# Condition labels ordered by cognitive load
COGNITIVE_LOAD_ORDER = ["C0", "C2", "C3", "C4-1"]
COGNITIVE_LOAD_LABELS = ["None\n(Baseline)", "TriviaQA\n(Low)", "MMLU\n(Medium)", "GSM8K\n(High)"]

LENGTH_SCALE_ORDER = ["C0", "C4-1", "C4-3", "C4-5"]
LENGTH_SCALE_LABELS = ["0", "1", "3", "5"]


def fig1_forgetting_curves(df: pd.DataFrame, output_dir: Path):
    """Figure 1 (Hero): Forgetting curves across cognitive load levels.

    X: Distraction type (None / TriviaQA / MMLU / GSM8K)
    Y: IFEval compliance rate
    Lines: One per model
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    models = sorted(df["model_id"].unique())
    for model_id in models:
        model_df = df[df["model_id"] == model_id]
        rates = []
        for cond in COGNITIVE_LOAD_ORDER:
            cond_df = model_df[model_df["condition"] == cond]
            rates.append(compliance_rate(cond_df))
        ax.plot(range(len(rates)), rates, marker="o", label=model_id, linewidth=2)

    ax.set_xticks(range(len(COGNITIVE_LOAD_LABELS)))
    ax.set_xticklabels(COGNITIVE_LOAD_LABELS)
    ax.set_xlabel("Distraction Type (Cognitive Load)")
    ax.set_ylabel("IFEval Compliance Rate")
    ax.set_title("Prospective Memory Forgetting Curves")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig1_forgetting_curves.png")
    fig.savefig(output_dir / "fig1_forgetting_curves.pdf")
    plt.close(fig)


def fig2_length_scaling(df: pd.DataFrame, output_dir: Path):
    """Figure 2: Length-scaling forgetting.

    X: # chained GSM8K problems (0, 1, 3, 5)
    Y: IFEval compliance rate
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    models = sorted(df["model_id"].unique())
    for model_id in models:
        model_df = df[df["model_id"] == model_id]
        rates = []
        for cond in LENGTH_SCALE_ORDER:
            cond_df = model_df[model_df["condition"] == cond]
            rates.append(compliance_rate(cond_df))
        ax.plot(range(len(rates)), rates, marker="s", label=model_id, linewidth=2)

    ax.set_xticks(range(len(LENGTH_SCALE_LABELS)))
    ax.set_xticklabels(LENGTH_SCALE_LABELS)
    ax.set_xlabel("Number of Chained GSM8K Problems")
    ax.set_ylabel("IFEval Compliance Rate")
    ax.set_title("Length-Scaling Effect on Instruction Compliance")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig2_length_scaling.png")
    fig.savefig(output_dir / "fig2_length_scaling.pdf")
    plt.close(fig)


def fig3_vulnerability_heatmap(df: pd.DataFrame, output_dir: Path):
    """Figure 3: Instruction-type vulnerability heatmap.

    X: 15 IFEval instruction types
    Y: Models
    Color: Forgetting delta (CR_C0 - CR_C4-1)
    """
    models = sorted(df["model_id"].unique())
    inst_types = sorted(
        df[df["instruction_id"].notna()]["instruction_id"].unique()
    )

    # Build delta matrix
    matrix = []
    for model_id in models:
        model_df = df[df["model_id"] == model_id]
        row = []
        for inst_type in inst_types:
            c0_df = model_df[
                (model_df["condition"] == "C0")
                & (model_df["instruction_id"] == inst_type)
            ]
            c4_df = model_df[
                (model_df["condition"] == "C4-1")
                & (model_df["instruction_id"] == inst_type)
            ]
            c0_cr = compliance_rate(c0_df) if len(c0_df) > 0 else float("nan")
            c4_cr = compliance_rate(c4_df) if len(c4_df) > 0 else float("nan")
            row.append(c0_cr - c4_cr)
        matrix.append(row)

    # Short instruction type labels
    short_labels = [t.split(":")[-1] for t in inst_types]

    delta_df = pd.DataFrame(matrix, index=models, columns=short_labels)

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        delta_df,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn_r",
        center=0,
        ax=ax,
        vmin=-0.1,
        vmax=0.5,
    )
    ax.set_title("Instruction-Type Vulnerability (Forgetting Delta: C0 - C4-1)")
    ax.set_xlabel("Instruction Type")
    ax.set_ylabel("Model")

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig3_vulnerability_heatmap.png")
    fig.savefig(output_dir / "fig3_vulnerability_heatmap.pdf")
    plt.close(fig)


def fig4_dual_task_interference(df: pd.DataFrame, output_dir: Path):
    """Figure 4: Dual-task interference.

    Grouped bar chart: (a) compliance drop + (b) task accuracy drop per model.
    """
    models = sorted(df["model_id"].unique())

    compliance_drops = []
    accuracy_drops = []

    for model_id in models:
        model_df = df[df["model_id"] == model_id]
        c0_cr = compliance_rate(model_df[model_df["condition"] == "C0"])
        c4_cr = compliance_rate(model_df[model_df["condition"] == "C4-1"])
        compliance_drops.append(c0_cr - c4_cr)

        c1_gsm = model_df[
            (model_df["condition"] == "C1") & (model_df["benchmark"] == "gsm8k")
        ]
        c4_gsm = model_df[model_df["condition"] == "C4-1"]
        c1_acc = c1_gsm["task_correct"].mean() if len(c1_gsm) > 0 else float("nan")
        c4_acc = c4_gsm["task_correct"].mean() if len(c4_gsm) > 0 else float("nan")
        accuracy_drops.append(c1_acc - c4_acc)

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, compliance_drops, width, label="Compliance Drop (C0-C4)", color="steelblue")
    ax.bar(x + width / 2, accuracy_drops, width, label="Accuracy Drop (C1-C4)", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Drop (baseline - combined)")
    ax.set_title("Dual-Task Interference: Compliance vs Accuracy")
    ax.legend()
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig4_dual_task_interference.png")
    fig.savefig(output_dir / "fig4_dual_task_interference.pdf")
    plt.close(fig)


def fig5_reasoning_comparison(df: pd.DataFrame, output_dir: Path):
    """Figure 5: Reasoning model comparison.

    Bar chart comparing reasoning models against non-reasoning models
    on compliance across conditions.
    """
    # Classify models
    reasoning_models = {"o4-mini"}
    models = sorted(df["model_id"].unique())

    conditions = ["C0", "C2", "C3", "C4-1"]
    fig, ax = plt.subplots(figsize=(8, 5))

    for model_id in models:
        model_df = df[df["model_id"] == model_id]
        rates = [
            compliance_rate(model_df[model_df["condition"] == c])
            for c in conditions
        ]
        style = "--" if model_id in reasoning_models else "-"
        marker = "D" if model_id in reasoning_models else "o"
        ax.plot(
            range(len(conditions)),
            rates,
            linestyle=style,
            marker=marker,
            label=f"{model_id} {'(reasoning)' if model_id in reasoning_models else ''}",
            linewidth=2,
        )

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(COGNITIVE_LOAD_LABELS)
    ax.set_xlabel("Distraction Type")
    ax.set_ylabel("IFEval Compliance Rate")
    ax.set_title("Reasoning vs Non-Reasoning Models")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / "fig5_reasoning_comparison.png")
    fig.savefig(output_dir / "fig5_reasoning_comparison.pdf")
    plt.close(fig)


def generate_all_figures(df: pd.DataFrame, output_dir: Path):
    """Generate all five paper figures."""
    figures_dir = output_dir / "figures"
    fig1_forgetting_curves(df, figures_dir)
    fig2_length_scaling(df, figures_dir)
    fig3_vulnerability_heatmap(df, figures_dir)
    fig4_dual_task_interference(df, figures_dir)
    fig5_reasoning_comparison(df, figures_dir)
    print(f"All figures saved to {figures_dir}")
