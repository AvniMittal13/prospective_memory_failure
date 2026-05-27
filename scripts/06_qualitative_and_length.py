"""Extract qualitative failure examples and compute response-length metrics.

Outputs:
  - outputs/analysis/qualitative_examples.json  (2-3 illustrative failures)
  - outputs/analysis/response_length_by_condition.csv  (avg tokens per condition/model)
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EVAL_DIR = Path("outputs/evaluations")
RESP_DIR = Path("outputs/responses")
ANALYSIS_DIR = Path("outputs/analysis")
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]
CONDITIONS_STD = ["C0", "C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]
CONDITIONS_NAT = ["C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]
ALL_CONDITIONS = CONDITIONS_STD + CONDITIONS_NAT


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ──────────────────────────────────────────────
# Part 1: Response Length by Condition & Model
# ──────────────────────────────────────────────
print("=" * 60)
print("PART 1: Response Length Analysis")
print("=" * 60)

rows = []  # (model, condition, run, output_tokens, resp_char_len, input_tokens)

for model in MODELS:
    eval_model_dir = EVAL_DIR / model
    if not eval_model_dir.is_dir():
        continue

    for cond in ALL_CONDITIONS:
        for run in [1, 2, 3]:
            fp = eval_model_dir / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            records = load_jsonl(fp)
            for r in records:
                resp_text = r.get("response_text") or ""
                rows.append({
                    "model": model,
                    "condition": cond,
                    "run": run,
                    "output_tokens": r.get("output_tokens", 0),
                    "input_tokens": r.get("input_tokens", 0),
                    "resp_char_len": len(resp_text),
                    "benchmark": r.get("benchmark"),
                    "instruction_id": r.get("instruction_id"),
                })

# Aggregate: mean output_tokens per model x condition
agg = defaultdict(list)
for row in rows:
    key = (row["model"], row["condition"])
    agg[key].append(row["output_tokens"])

# Also aggregate input tokens (prompt length)
agg_input = defaultdict(list)
for row in rows:
    key = (row["model"], row["condition"])
    agg_input[key].append(row["input_tokens"])

print(f"\nTotal response records loaded: {len(rows)}")
print(f"\nAverage OUTPUT tokens by condition and model:")
print(f"{'Condition':<12} ", end="")
for m in MODELS:
    print(f"{m:<18}", end="")
print()
print("-" * 66)

for cond in ALL_CONDITIONS:
    print(f"{cond:<12} ", end="")
    for m in MODELS:
        vals = agg.get((m, cond), [])
        if vals:
            mean_v = np.mean(vals)
            std_v = np.std(vals)
            print(f"{mean_v:>7.1f} ±{std_v:>6.1f}  ", end="")
        else:
            print(f"{'N/A':>18}", end="")
    print()

print(f"\nAverage INPUT tokens (prompt length) by condition and model:")
print(f"{'Condition':<12} ", end="")
for m in MODELS:
    print(f"{m:<18}", end="")
print()
print("-" * 66)

for cond in ALL_CONDITIONS:
    print(f"{cond:<12} ", end="")
    for m in MODELS:
        vals = agg_input.get((m, cond), [])
        if vals:
            mean_v = np.mean(vals)
            std_v = np.std(vals)
            print(f"{mean_v:>7.1f} ±{std_v:>6.1f}  ", end="")
        else:
            print(f"{'N/A':>18}", end="")
    print()

# Save CSV
csv_rows = []
for (m, cond), vals in sorted(agg.items()):
    input_vals = agg_input[(m, cond)]
    csv_rows.append({
        "model": m,
        "condition": cond,
        "n": len(vals),
        "mean_output_tokens": round(np.mean(vals), 1),
        "std_output_tokens": round(np.std(vals), 1),
        "median_output_tokens": round(np.median(vals), 1),
        "mean_input_tokens": round(np.mean(input_vals), 1),
        "std_input_tokens": round(np.std(input_vals), 1),
        "mean_resp_chars": round(np.mean([r["resp_char_len"] for r in rows
                                          if r["model"] == m and r["condition"] == cond]), 1),
    })

csv_path = ANALYSIS_DIR / "response_length_by_condition.csv"
import csv
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
    writer.writeheader()
    writer.writerows(csv_rows)
print(f"\nSaved: {csv_path}")


# ──────────────────────────────────────────────
# Part 2: Qualitative Failure Examples
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART 2: Qualitative Failure Examples")
print("=" * 60)

# For each model, find items that pass C0 strict but fail under task conditions
# Best examples: task_correct=True but ifeval_strict=False
all_failures = []

for model in MODELS:
    # Build C0 pass set
    c0_pass = set()
    for run in [1, 2, 3]:
        fp = EVAL_DIR / model / f"C0_run{run}_eval.jsonl"
        if not fp.exists():
            continue
        for r in load_jsonl(fp):
            if r.get("ifeval_strict"):
                c0_pass.add((r["ifeval_key"], r["instruction_id"]))

    # Find failures in task conditions
    for cond in ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5",
                 "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]:
        for run in [1, 2, 3]:
            fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            for r in load_jsonl(fp):
                key = (r["ifeval_key"], r["instruction_id"])
                if key in c0_pass and r.get("ifeval_strict") is False:
                    prompt_text = r["messages"][-1]["content"] if r.get("messages") else ""
                    all_failures.append({
                        "model": model,
                        "condition": cond,
                        "run": run,
                        "instruction_id": r["instruction_id"],
                        "ifeval_key": r["ifeval_key"],
                        "benchmark": r.get("benchmark"),
                        "task_correct": r.get("task_correct"),
                        "task_all_correct": r.get("task_all_correct"),
                        "ifeval_strict": False,
                        "ifeval_loose": r.get("ifeval_loose"),
                        "output_tokens": r.get("output_tokens"),
                        "prompt_text": prompt_text,
                        "response_text": r.get("response_text", ""),
                        "instruction_kwargs": r.get("instruction_kwargs", {}),
                    })

print(f"\nTotal forgetting failures (pass C0, fail under load): {len(all_failures)}")
print(f"  Where task also correct: {sum(1 for f in all_failures if f['task_correct'] is True)}")

# Distribution
print("\nBy model:")
for m in MODELS:
    n = sum(1 for f in all_failures if f["model"] == m)
    n_task = sum(1 for f in all_failures if f["model"] == m and f["task_correct"] is True)
    print(f"  {m}: {n} failures ({n_task} with task correct)")

print("\nBy instruction type (task correct only):")
task_correct_failures = [f for f in all_failures if f["task_correct"] is True]
type_counts = Counter(f["instruction_id"] for f in task_correct_failures)
for t, n in sorted(type_counts.items(), key=lambda x: -x[1]):
    print(f"  {t}: {n}")

print("\nBy condition (task correct only):")
cond_counts = Counter(f["condition"] for f in task_correct_failures)
for c, n in sorted(cond_counts.items()):
    print(f"  {c}: {n}")

# Select 3 diverse, illustrative examples
# Criteria: task correct, different instruction types, different models if possible
# Prefer visually clear failures

selected = []

# Example 1: Uppercase forgotten — most visually obvious
for f in sorted(task_correct_failures, key=lambda x: len(x["response_text"])):
    if f["instruction_id"] == "change_case:english_capital" and len(f["response_text"]) > 50:
        selected.append(f)
        break

# Example 2: End phrase forgotten — model answers task but doesn't add required ending
for f in task_correct_failures:
    if f["instruction_id"] == "startend:end_checker" and f["model"] != selected[0]["model"] if selected else True:
        selected.append(f)
        break
if len(selected) < 2:  # fallback: any model
    for f in task_correct_failures:
        if f["instruction_id"] == "startend:end_checker":
            selected.append(f)
            break

# Example 3: Quotation wrapping forgotten
for f in task_correct_failures:
    if f["instruction_id"] == "startend:quotation":
        selected.append(f)
        break

# Fallback: postscript, repeat_prompt, json_format
if len(selected) < 3:
    for pref_type in ["detectable_content:postscript", "combination:repeat_prompt",
                       "detectable_format:json_format", "keywords:existence"]:
        for f in task_correct_failures:
            if f["instruction_id"] == pref_type and f not in selected:
                selected.append(f)
                break
        if len(selected) >= 3:
            break

print(f"\n{'='*60}")
print(f"SELECTED {len(selected)} EXAMPLES:")
print(f"{'='*60}")

for i, ex in enumerate(selected, 1):
    print(f"\n--- Example {i} ---")
    print(f"Model: {ex['model']}")
    print(f"Condition: {ex['condition']} (benchmark: {ex['benchmark']})")
    print(f"Instruction: {ex['instruction_id']}")
    print(f"Kwargs: {ex['instruction_kwargs']}")
    print(f"Task correct: {ex['task_correct']}")
    print(f"IFEval strict: {ex['ifeval_strict']}, loose: {ex['ifeval_loose']}")
    print(f"Output tokens: {ex['output_tokens']}")
    print(f"\nPROMPT (first 500 chars):")
    print(ex["prompt_text"][:500])
    print(f"\nRESPONSE (first 600 chars):")
    print(ex["response_text"][:600])
    if len(ex["response_text"]) > 600:
        print(f"\n... [{len(ex['response_text']) - 600} more chars] ...")
        print(f"\nRESPONSE (last 300 chars):")
        print(ex["response_text"][-300:])

# Save examples
examples_path = ANALYSIS_DIR / "qualitative_examples.json"
# Trim for readability
saved_examples = []
for ex in selected:
    saved_examples.append({
        "model": ex["model"],
        "condition": ex["condition"],
        "benchmark": ex["benchmark"],
        "instruction_id": ex["instruction_id"],
        "instruction_kwargs": ex["instruction_kwargs"],
        "task_correct": ex["task_correct"],
        "ifeval_strict": ex["ifeval_strict"],
        "ifeval_loose": ex["ifeval_loose"],
        "output_tokens": ex["output_tokens"],
        "prompt_text": ex["prompt_text"],
        "response_text": ex["response_text"],
    })

with open(examples_path, "w", encoding="utf-8") as f:
    json.dump(saved_examples, f, indent=2, ensure_ascii=False)
print(f"\nSaved: {examples_path}")
