"""Table generation for the ProMem paper (CSV + LaTeX)."""

from pathlib import Path

import pandas as pd

from .metrics import compliance_rate, task_accuracy, per_model_condition_matrix


def table1_full_results(df: pd.DataFrame, output_dir: Path):
    """Table 1: Full results matrix (models x conditions).

    Shows IFEval strict/loose compliance + task accuracy per cell.
    """
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Strict compliance matrix
    strict = per_model_condition_matrix(df, strict=True)
    loose = per_model_condition_matrix(df, strict=False)

    # Task accuracy per model per benchmark condition
    task_conditions = ["C1", "C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]
    task_acc_rows = []
    for model_id in sorted(df["model_id"].unique()):
        model_df = df[df["model_id"] == model_id]
        row = {"model_id": model_id}
        for cond in task_conditions:
            cond_df = model_df[model_df["condition"] == cond]
            row[f"{cond}_task_acc"] = task_accuracy(cond_df)
        task_acc_rows.append(row)
    task_df = pd.DataFrame(task_acc_rows).set_index("model_id")

    # Save CSVs
    strict.to_csv(tables_dir / "compliance_strict.csv")
    loose.to_csv(tables_dir / "compliance_loose.csv")
    task_df.to_csv(tables_dir / "task_accuracy.csv")

    # Generate LaTeX
    latex = strict.to_latex(float_format="%.3f", caption="IFEval Strict Compliance Rate")
    (tables_dir / "table1_compliance.tex").write_text(latex, encoding="utf-8")

    print(f"Tables saved to {tables_dir}")


def table2_forgetting_deltas(df: pd.DataFrame, output_dir: Path):
    """Table 2: Forgetting deltas per model per condition."""
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_id in sorted(df["model_id"].unique()):
        model_df = df[df["model_id"] == model_id]
        c0_cr = compliance_rate(model_df[model_df["condition"] == "C0"])
        row = {"model_id": model_id, "C0_CR": c0_cr}
        for cond in ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]:
            cx_cr = compliance_rate(model_df[model_df["condition"] == cond])
            row[f"Delta_{cond}"] = c0_cr - cx_cr
            row[f"CR_{cond}"] = cx_cr
        rows.append(row)

    delta_df = pd.DataFrame(rows).set_index("model_id")
    delta_df.to_csv(tables_dir / "forgetting_deltas.csv")

    latex = delta_df.to_latex(float_format="%.3f", caption="Forgetting Deltas")
    (tables_dir / "table2_deltas.tex").write_text(latex, encoding="utf-8")


def generate_all_tables(df: pd.DataFrame, output_dir: Path):
    """Generate all paper tables."""
    table1_full_results(df, output_dir)
    table2_forgetting_deltas(df, output_dir)
