"""Metrics computation for ProMem analysis."""

import pandas as pd
import numpy as np


def compliance_rate(df: pd.DataFrame, strict: bool = True) -> float:
    """Compute IFEval compliance rate. Excludes None values.

    Args:
        df: DataFrame with ifeval_strict/ifeval_loose columns.
        strict: Whether to use strict or loose compliance.

    Returns:
        Compliance rate as a float in [0, 1].
    """
    col = "ifeval_strict" if strict else "ifeval_loose"
    valid = df[df[col].notna()]
    if len(valid) == 0:
        return float("nan")
    return valid[col].mean()


def task_accuracy(df: pd.DataFrame) -> float:
    """Compute task accuracy rate. Excludes None values.

    For GSM8K chains, uses task_all_correct.
    """
    if "task_all_correct" in df.columns and df["task_all_correct"].notna().any():
        col = "task_all_correct"
    else:
        col = "task_correct"

    valid = df[df[col].notna()]
    if len(valid) == 0:
        return float("nan")
    return valid[col].mean()


def forgetting_delta(cr_baseline: float, cr_condition: float) -> float:
    """Compute forgetting delta: CR(C0) - CR(Cx).

    Positive value = forgetting occurred.
    """
    return cr_baseline - cr_condition


def dual_task_cost(acc_baseline: float, acc_condition: float) -> float:
    """Compute dual-task cost: Acc(C1) - Acc(Cx).

    Positive value = interference from instruction following.
    """
    return acc_baseline - acc_condition


def per_type_compliance(df: pd.DataFrame, strict: bool = True) -> pd.Series:
    """Compliance rate broken down by instruction type.

    Returns:
        Series indexed by instruction_id with compliance rates.
    """
    col = "ifeval_strict" if strict else "ifeval_loose"
    return df.groupby("instruction_id")[col].mean()


def per_model_condition_matrix(
    df: pd.DataFrame, strict: bool = True
) -> pd.DataFrame:
    """Pivot table: models x conditions -> compliance rate.

    Returns:
        DataFrame with model_id as index, conditions as columns.
    """
    col = "ifeval_strict" if strict else "ifeval_loose"
    return df.pivot_table(
        values=col,
        index="model_id",
        columns="condition",
        aggfunc="mean",
    )


def compute_all_metrics(df: pd.DataFrame) -> dict:
    """Compute all summary metrics from the full evaluation DataFrame.

    Returns:
        Dict with keys:
        - compliance_by_model_condition: pivot table
        - forgetting_deltas: dict of model -> condition -> delta
        - per_type: dict of model -> instruction_type -> compliance
    """
    metrics = {}

    # Compliance matrix
    metrics["compliance_strict"] = per_model_condition_matrix(df, strict=True)
    metrics["compliance_loose"] = per_model_condition_matrix(df, strict=False)

    # Forgetting deltas per model
    deltas = {}
    for model_id in df["model_id"].unique():
        model_df = df[df["model_id"] == model_id]
        c0_cr = compliance_rate(model_df[model_df["condition"] == "C0"])
        model_deltas = {}
        for cond in ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]:
            cx_cr = compliance_rate(model_df[model_df["condition"] == cond])
            model_deltas[cond] = forgetting_delta(c0_cr, cx_cr)
        deltas[model_id] = model_deltas
    metrics["forgetting_deltas"] = deltas

    # Per instruction type per model
    per_type = {}
    for model_id in df["model_id"].unique():
        model_df = df[df["model_id"] == model_id]
        per_type[model_id] = per_type_compliance(model_df).to_dict()
    metrics["per_type"] = per_type

    return metrics
