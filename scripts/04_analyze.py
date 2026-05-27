"""Step 4: Analyze — compute metrics and run statistical tests.

Usage:
    python scripts/04_analyze.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.config.settings import ExperimentConfig
from promem.analysis.loader import load_all_evaluations
from promem.analysis.metrics import compute_all_metrics
from promem.analysis.statistics import bootstrap_ci, cohens_h, logistic_regression

import numpy as np
import pandas as pd


def main():
    config = ExperimentConfig()
    evaluations_dir = PROJECT_ROOT / config.evaluations_dir
    analysis_dir = config.get_analysis_path()
    analysis_dir.mkdir(parents=True, exist_ok=True)

    print("Loading evaluation results...")
    df = load_all_evaluations(evaluations_dir)
    if df.empty:
        print("No evaluation results found. Run scripts 01-03 first.")
        return

    print(f"Loaded {len(df)} records across {df['model_id'].nunique()} models")
    print(f"Conditions: {sorted(df['condition'].unique())}")

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_all_metrics(df)

    # Print compliance matrix
    print("\n=== Strict Compliance Rate ===")
    print(metrics["compliance_strict"].to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n=== Forgetting Deltas (C0 - Cx) ===")
    delta_df = pd.DataFrame(metrics["forgetting_deltas"]).T
    print(delta_df.to_string(float_format=lambda x: f"{x:.3f}"))

    # Bootstrap CIs for C0 vs C4-1
    print("\n=== Bootstrap 95% CIs (C0 vs C4-1) ===")
    for model_id in df["model_id"].unique():
        model_df = df[df["model_id"] == model_id]
        c0_data = model_df[model_df["condition"] == "C0"]["ifeval_strict"].dropna().values
        c4_data = model_df[model_df["condition"] == "C4-1"]["ifeval_strict"].dropna().values

        if len(c0_data) > 0 and len(c4_data) > 0:
            c0_ci = bootstrap_ci(c0_data)
            c4_ci = bootstrap_ci(c4_data)
            h = cohens_h(c0_data.mean(), c4_data.mean())
            print(
                f"  {model_id}: C0={c0_data.mean():.3f} {c0_ci}, "
                f"C4-1={c4_data.mean():.3f} {c4_ci}, h={h:.3f}"
            )

    # Logistic regression
    print("\n=== Logistic Regression ===")
    try:
        lr_model = logistic_regression(df)
        print(lr_model.summary2().tables[1].to_string())
    except Exception as e:
        print(f"  Regression failed: {e}")

    # Save metrics summary
    metrics["compliance_strict"].to_csv(analysis_dir / "compliance_strict.csv")
    delta_df.to_csv(analysis_dir / "forgetting_deltas.csv")

    print(f"\nAnalysis saved to {analysis_dir}")


if __name__ == "__main__":
    main()
