"""Generate paper-optimized figures for the ACL paper.

All figures sized for ACL single-column (3.25in) or double-column (6.75in).
Consistent color scheme, font sizes, and styling.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ── Style ──
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "font.family": "serif",
    "mathtext.fontset": "cm",
})

COLORS = {
    "o4-mini": "#d62728",
    "deepseek-v3.1": "#1f77b4",
    "llama-3.3-70b": "#2ca02c",
}
MARKERS = {"o4-mini": "D", "deepseek-v3.1": "o", "llama-3.3-70b": "s"}
MODEL_LABELS = {"o4-mini": "o4-mini", "deepseek-v3.1": "DeepSeek-V3.1", "llama-3.3-70b": "Llama-3.3-70B"}
MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]

COL_W = 3.25  # ACL single column width in inches
FULL_W = 6.75  # ACL full width


def load_compliance(model, condition):
    total = passed = 0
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
    return {"rate": passed / total if total else float("nan"), "by_type": dict(by_type)}


def load_compliance_per_run(model, condition):
    """Return list of per-run compliance rates for error bar computation."""
    rates = []
    for run in [1, 2, 3]:
        path = PROJECT_ROOT / f"outputs/evaluations/{model}/{condition}_run{run}_eval.jsonl"
        if not path.exists():
            continue
        total = passed = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                s = rec.get("ifeval_strict")
                if s is not None:
                    total += 1
                    if s:
                        passed += 1
        if total > 0:
            rates.append(passed / total)
    return rates


def ci95_from_runs(rates):
    """Compute 95% CI half-width from per-run rates using t-distribution."""
    if len(rates) < 2:
        return 0.0
    from scipy import stats as sp_stats
    se = np.std(rates, ddof=1) / np.sqrt(len(rates))
    t_crit = sp_stats.t.ppf(0.975, df=len(rates) - 1)
    return t_crit * se


def type_rate(by_type, iid):
    d = by_type.get(iid, {"total": 0, "passed": 0})
    return d["passed"] / d["total"] if d["total"] else float("nan")


OUT = PROJECT_ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════
# Figure 1: HERO — V1 vs V2 side-by-side forgetting curves
# ═══════════════════════════════════════════════
def fig1_hero():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_W, 2.5), sharey=True)

    conds_v1 = ["C0", "C2", "C3", "C4-1", "C4-5", "C5"]
    conds_v2 = ["C0", "C2-nat", "C3-nat", "C4-1-nat", "C4-5-nat", "C5-nat"]
    labels = ["None\n(Baseline)", "TriviaQA\n(Low)", "MMLU\n(Med)", "GSM8K\n(High)", "5\u00d7GSM8K", "CNN/DM\n(Long)"]
    n = len(conds_v1)

    for model in MODELS:
        v1 = [load_compliance(model, c)["rate"] * 100 for c in conds_v1]
        v2 = [load_compliance(model, c)["rate"] * 100 for c in conds_v2]
        v1_ci = [ci95_from_runs(load_compliance_per_run(model, c)) * 100 for c in conds_v1]
        v2_ci = [ci95_from_runs(load_compliance_per_run(model, c)) * 100 for c in conds_v2]
        ax1.plot(range(n), v1, marker=MARKERS[model], color=COLORS[model],
                 label=MODEL_LABELS[model], linewidth=1.5, markersize=5)
        ax1.fill_between(range(n), [v - e for v, e in zip(v1, v1_ci)],
                         [v + e for v, e in zip(v1, v1_ci)],
                         color=COLORS[model], alpha=0.12)
        ax2.plot(range(n), v2, marker=MARKERS[model], color=COLORS[model],
                 label=MODEL_LABELS[model], linewidth=1.5, markersize=5)
        ax2.fill_between(range(n), [v - e for v, e in zip(v2, v2_ci)],
                         [v + e for v, e in zip(v2, v2_ci)],
                         color=COLORS[model], alpha=0.12)

    for ax, title in [(ax1, "(a) With Reminder"), (ax2, "(b) Natural Embedding")]:
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels)
        ax.set_ylim(60, 102)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.grid(True, alpha=0.2)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    ax1.set_ylabel("IFEval Strict Compliance")
    ax2.legend(loc="lower left", framealpha=0.9)

    fig.tight_layout(w_pad=0.5)
    fig.savefig(OUT / "paper_fig1_hero.pdf", bbox_inches="tight")
    fig.savefig(OUT / "paper_fig1_hero.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig1: Hero (Reminder vs Natural curves, with 95% CIs)")


# ═══════════════════════════════════════════════
# Figure 2: Forgetting deltas bar chart (V2 only)
# ═══════════════════════════════════════════════
def fig2_forgetting_deltas():
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))

    conds = ["C2-nat", "C3-nat", "C4-1-nat", "C4-5-nat", "C5-nat"]
    labels = ["TriviaQA", "MMLU", "GSM8K", "5\u00d7GSM8K", "CNN/DM"]
    x = np.arange(len(conds))
    width = 0.22

    for i, model in enumerate(MODELS):
        c0_runs = load_compliance_per_run(model, "C0")
        c0_mean = np.mean(c0_runs) * 100
        deltas = []
        delta_cis = []
        for c in conds:
            cx_runs = load_compliance_per_run(model, c)
            per_run_deltas = [(c0_runs[j] - cx_runs[j]) * 100 for j in range(min(len(c0_runs), len(cx_runs)))]
            deltas.append(np.mean(per_run_deltas))
            delta_cis.append(ci95_from_runs([d / 100 for d in per_run_deltas]) * 100)
        bars = ax.bar(x + (i - 1) * width, deltas, width, label=MODEL_LABELS[model],
                       color=COLORS[model], alpha=0.85, edgecolor="white", linewidth=0.5,
                       yerr=delta_cis, capsize=2, error_kw={"linewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Forgetting \u0394 (pp)")
    ax.set_title("Compliance Drop vs. Baseline", fontsize=9, fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.15, axis="y")
    ax.set_ylim(-5, 25)

    fig.tight_layout()
    fig.savefig(OUT / "paper_fig2_deltas.pdf", bbox_inches="tight")
    fig.savefig(OUT / "paper_fig2_deltas.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig2: Forgetting deltas (with 95% CIs)")


# ═══════════════════════════════════════════════
# Figure 3: Salience effect (V1 - V2 gap)
# ═══════════════════════════════════════════════
def fig3_salience():
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))

    pairs = [("C2", "C2-nat"), ("C3", "C3-nat"), ("C4-1", "C4-1-nat"), ("C5", "C5-nat")]
    labels = ["TriviaQA", "MMLU", "GSM8K", "CNN/DM"]
    x = np.arange(len(pairs))
    width = 0.22

    for i, model in enumerate(MODELS):
        gaps = []
        gap_cis = []
        for v1, v2 in pairs:
            v1_runs = load_compliance_per_run(model, v1)
            v2_runs = load_compliance_per_run(model, v2)
            per_run_gaps = [(v1_runs[j] - v2_runs[j]) * 100 for j in range(min(len(v1_runs), len(v2_runs)))]
            gaps.append(np.mean(per_run_gaps))
            gap_cis.append(ci95_from_runs([g / 100 for g in per_run_gaps]) * 100)
        ax.bar(x + (i - 1) * width, gaps, width, label=MODEL_LABELS[model],
               color=COLORS[model], alpha=0.85, edgecolor="white", linewidth=0.5,
               yerr=gap_cis, capsize=2, error_kw={"linewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Reminder \u2212 Natural Gap (pp)")
    ax.set_title("Compliance Gain from Reminder", fontsize=9, fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.15, axis="y")
    ax.set_ylim(-3, 28)

    fig.tight_layout()
    fig.savefig(OUT / "paper_fig3_salience.pdf", bbox_inches="tight")
    fig.savefig(OUT / "paper_fig3_salience.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig3: Salience effect (with 95% CIs)")


# ═══════════════════════════════════════════════
# Figure 4: Length scaling (V2)
# ═══════════════════════════════════════════════
def fig4_length():
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))

    conds = ["C0", "C4-1-nat", "C4-3-nat", "C4-5-nat"]
    labels = ["0\n(Baseline)", "1", "3", "5"]

    for model in MODELS:
        rates = [load_compliance(model, c)["rate"] * 100 for c in conds]
        cis = [ci95_from_runs(load_compliance_per_run(model, c)) * 100 for c in conds]
        ax.plot(range(4), rates, marker=MARKERS[model], color=COLORS[model],
                label=MODEL_LABELS[model], linewidth=1.5, markersize=5)
        ax.fill_between(range(4), [r - e for r, e in zip(rates, cis)],
                        [r + e for r, e in zip(rates, cis)],
                        color=COLORS[model], alpha=0.12)

    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_xlabel("# Chained GSM8K Problems")
    ax.set_ylabel("Compliance (%)")
    ax.set_title("Chain-Length Scaling", fontsize=9, fontweight="bold")
    ax.set_ylim(55, 100)
    ax.legend(loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUT / "paper_fig4_length.pdf", bbox_inches="tight")
    fig.savefig(OUT / "paper_fig4_length.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig4: Length scaling (with 95% CIs)")


# ═══════════════════════════════════════════════
# Figure 5: Per-type vulnerability heatmap (V2)
# ═══════════════════════════════════════════════
def fig5_heatmap():
    sample = load_compliance(MODELS[0], "C0")
    all_types = sorted(sample["by_type"].keys())

    # Readable short names
    short_names = {
        "change_case:english_capital": "uppercase",
        "change_case:english_lowercase": "lowercase",
        "keywords:existence": "keywords",
        "keywords:forbidden_words": "forbidden",
        "detectable_content:postscript": "postscript",
        "startend:end_checker": "end phrase",
        "detectable_format:json_format": "JSON",
        "detectable_format:title": "title <<>>",
        "punctuation:no_comma": "no comma",
        "detectable_content:number_placeholders": "placeholders",
        "detectable_format:number_bullet_lists": "bullet list",
        "length_constraints:number_words": "word count",
        "detectable_format:number_highlighted_sections": "highlights",
        "combination:repeat_prompt": "repeat",
        "startend:quotation": "quotation",
    }
    labels = [short_names.get(t, t.split(":")[-1]) for t in all_types]

    matrix = []
    for model in MODELS:
        c0 = load_compliance(model, "C0")
        c4 = load_compliance(model, "C4-1-nat")
        row = []
        for iid in all_types:
            r0 = type_rate(c0["by_type"], iid)
            r4 = type_rate(c4["by_type"], iid)
            row.append((r0 - r4) * 100 if not (np.isnan(r0) or np.isnan(r4)) else 0)
        matrix.append(row)

    df = pd.DataFrame(matrix, index=[MODEL_LABELS[m] for m in MODELS], columns=labels)

    # Sort columns by average delta (most vulnerable first)
    col_order = df.mean().sort_values(ascending=False).index
    df = df[col_order]

    fig, ax = plt.subplots(figsize=(FULL_W, 1.8))
    sns.heatmap(
        df, annot=True, fmt=".0f", cmap="RdYlGn_r", center=0, ax=ax,
        vmin=-10, vmax=55, linewidths=0.4, linecolor="white",
        cbar_kws={"label": "Δ (pp)", "shrink": 0.8},
        annot_kws={"size": 6},
    )
    ax.set_title("Instruction-Type Vulnerability: Forgetting Δ = C0 − C4-1-nat (pp)", fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(OUT / "paper_fig5_heatmap.pdf", bbox_inches="tight")
    fig.savefig(OUT / "paper_fig5_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig5: Vulnerability heatmap")


# ═══════════════════════════════════════════════
# Figure 6: Constraint category analysis
# ═══════════════════════════════════════════════
def fig6_categories():
    """Average forgetting delta by constraint CATEGORY (not individual type)."""
    categories = {
        "Terminal": ["startend:end_checker", "detectable_content:postscript", "startend:quotation"],
        "Structural": ["detectable_format:json_format", "detectable_format:title",
                        "detectable_format:number_bullet_lists", "detectable_format:number_highlighted_sections"],
        "Case": ["change_case:english_capital", "change_case:english_lowercase"],
        "Keyword": ["keywords:existence", "keywords:forbidden_words"],
        "Counting": ["detectable_content:number_placeholders", "length_constraints:number_words"],
        "Avoidance": ["punctuation:no_comma"],
    }

    fig, ax = plt.subplots(figsize=(COL_W, 2.4))

    cat_names = list(categories.keys())
    x = np.arange(len(cat_names))
    width = 0.22

    for i, model in enumerate(MODELS):
        c0 = load_compliance(model, "C0")
        c4 = load_compliance(model, "C4-1-nat")
        cat_deltas = []
        for cat in cat_names:
            deltas = []
            for iid in categories[cat]:
                r0 = type_rate(c0["by_type"], iid)
                r4 = type_rate(c4["by_type"], iid)
                if not (np.isnan(r0) or np.isnan(r4)):
                    deltas.append((r0 - r4) * 100)
            cat_deltas.append(np.mean(deltas) if deltas else 0)
        ax.bar(x + (i - 1) * width, cat_deltas, width, label=MODEL_LABELS[model],
               color=COLORS[model], alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(cat_names, rotation=30, ha="right")
    ax.set_ylabel("Avg. Forgetting Δ (pp)")
    ax.set_title("Forgetting by Constraint Category", fontsize=9, fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.15, axis="y")

    fig.tight_layout()
    fig.savefig(OUT / "paper_fig6_categories.pdf", bbox_inches="tight")
    fig.savefig(OUT / "paper_fig6_categories.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig6: Category analysis")


# ═══════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating paper-optimized figures...")
    fig1_hero()
    fig2_forgetting_deltas()
    fig3_salience()
    fig4_length()
    fig5_heatmap()
    fig6_categories()
    print(f"\nAll figures saved to {OUT}")
