"""Verify C4-5-nat prompt structure and compute detailed response-length stats."""
import json
from pathlib import Path

EVAL_DIR = Path("outputs/evaluations")
STIM_DIR = Path("outputs/stimuli")
MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# Check C4-5-nat prompt structure
print("=== C4-5-nat prompt check ===")
fp = STIM_DIR / "run_1" / "prompts" / "C4-5-nat.jsonl"
if fp.exists():
    recs = load_jsonl(fp)
    print(f"C4-5-nat: {len(recs)} prompts in run 1")
    if recs:
        r0 = recs[0]
        msg = r0["messages"][-1]["content"]
        print(f"First prompt length: {len(msg)} chars")
        print(f"First prompt:\n{msg[:600]}")
        print(f"...")
        print(f"{msg[-200:]}")
else:
    print(f"File not found: {fp}")

# Check C4-5 standard prompt for comparison
print("\n=== C4-5 standard prompt check ===")
fp2 = STIM_DIR / "run_1" / "prompts" / "C4-5.jsonl"
if fp2.exists():
    recs2 = load_jsonl(fp2)
    print(f"C4-5: {len(recs2)} prompts in run 1")
    if recs2:
        r0 = recs2[0]
        msg2 = r0["messages"][-1]["content"]
        print(f"First prompt length: {len(msg2)} chars")
        print(f"First prompt:\n{msg2[:600]}")
        print(f"...")
        print(f"{msg2[-200:]}")

# Now get DEFINITIVE response-length means per condition
# Use input_tokens from RESPONSE files (not eval) since some evals may drop messages
print("\n\n" + "=" * 80)
print("DEFINITIVE RESPONSE-LENGTH TABLE")
print("=" * 80)

import numpy as np

CONDITIONS = ["C0", "C2", "C3", "C4-1", "C4-3", "C4-5", "C5",
              "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]

# Table: condition | n | mean_input | mean_output (averaged across models)
for cond in CONDITIONS:
    all_input = []
    all_output = []
    per_model = {}
    for model in MODELS:
        m_input = []
        m_output = []
        for run in [1, 2, 3]:
            fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            for r in load_jsonl(fp):
                inp = r.get("input_tokens", 0)
                out = r.get("output_tokens", 0)
                m_input.append(inp)
                m_output.append(out)
        per_model[model] = (np.mean(m_input) if m_input else 0,
                           np.mean(m_output) if m_output else 0,
                           len(m_input))
        all_input.extend(m_input)
        all_output.extend(m_output)

    mean_in = np.mean(all_input) if all_input else 0
    mean_out = np.mean(all_output) if all_output else 0
    n = len(all_input)
    print(f"{cond:<12} n={n:<5} input={mean_in:>7.1f}  output={mean_out:>7.1f}  ", end="")
    for m in MODELS:
        mi, mo, mn = per_model.get(m, (0, 0, 0))
        print(f"  [{m}: in={mi:.0f}, out={mo:.0f}, n={mn}]", end="")
    print()

# Summary paragraph for the paper
print("\n\n=== SUMMARY FOR PAPER ===")
print("Input token ordering (prompt length):")
cond_means_input = {}
for cond in CONDITIONS:
    vals = []
    for model in MODELS:
        for run in [1, 2, 3]:
            fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            for r in load_jsonl(fp):
                vals.append(r.get("input_tokens", 0))
    if vals:
        cond_means_input[cond] = np.mean(vals)

for cond in sorted(cond_means_input, key=cond_means_input.get):
    print(f"  {cond}: {cond_means_input[cond]:.0f} tokens")
