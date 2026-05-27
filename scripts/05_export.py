"""Step 5: Export — generate final figures and LaTeX tables.

Usage:
    python scripts/05_export.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promem.config.settings import ExperimentConfig
from promem.analysis.loader import load_all_evaluations
from promem.analysis.figures import generate_all_figures
from promem.analysis.tables import generate_all_tables


def main():
    config = ExperimentConfig()
    evaluations_dir = PROJECT_ROOT / config.evaluations_dir
    analysis_dir = config.get_analysis_path()

    print("Loading evaluation results...")
    df = load_all_evaluations(evaluations_dir)
    if df.empty:
        print("No evaluation results found. Run scripts 01-04 first.")
        return

    print(f"Loaded {len(df)} records")

    print("\nGenerating figures...")
    generate_all_figures(df, analysis_dir)

    print("Generating tables...")
    generate_all_tables(df, analysis_dir)

    print(f"\nAll exports saved to {analysis_dir}")


if __name__ == "__main__":
    main()
