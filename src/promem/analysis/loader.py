"""Load evaluated JSONL results into pandas DataFrames."""

import json
from pathlib import Path

import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return results


def load_all_evaluations(evaluations_dir: Path) -> pd.DataFrame:
    """Load all evaluated JSONL files into a single DataFrame.

    Expects directory structure:
        evaluations_dir/{model_id}/{condition}_run{n}_eval.jsonl

    Returns:
        DataFrame with all results, including model_id column.
    """
    all_records = []

    for model_dir in evaluations_dir.iterdir():
        if not model_dir.is_dir():
            continue
        model_id = model_dir.name
        for jsonl_file in model_dir.glob("*_eval.jsonl"):
            records = load_jsonl(jsonl_file)
            for r in records:
                r["model_id"] = model_id
            all_records.extend(records)

    if not all_records:
        return pd.DataFrame()

    df = pd.DataFrame(all_records)

    # Clean up message column to save memory
    if "messages" in df.columns:
        df = df.drop(columns=["messages"])

    return df
