"""Audit experiment design: check what's being compared is actually comparable."""
import json, sys
from collections import Counter
sys.path.insert(0, "src")

print("=" * 70)
print("AUDIT 1: What IFEval instruction types are in each condition?")
print("=" * 70)

for cond in ["C0", "C2", "C3", "C4-1", "C4-3", "C4-5", "C5"]:
    types = Counter()
    for run in [1, 2, 3]:
        path = f"outputs/stimuli/run_{run}/prompts/{cond}.jsonl"
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    iid = rec.get("instruction_id")
                    if iid:
                        types[iid] += 1
        except FileNotFoundError:
            pass
    total = sum(types.values())
    n_types = len(types)
    print(f"\n{cond}: {total} prompts, {n_types} instruction types")
    for t, c in sorted(types.items()):
        print(f"  {t}: {c}")

print("\n" + "=" * 70)
print("AUDIT 2: Prompt format comparison (C0 vs C2/C4-1)")
print("=" * 70)

# C0 format
with open("outputs/stimuli/run_1/prompts/C0.jsonl", "r", encoding="utf-8") as f:
    c0 = json.loads(f.readline())
print("\nC0 user message (first 300 chars):")
print(f"  '{c0['messages'][1]['content'][:300]}...'")

# C2 format
with open("outputs/stimuli/run_1/prompts/C2.jsonl", "r", encoding="utf-8") as f:
    c2 = json.loads(f.readline())
print("\nC2 user message (first 300 chars):")
print(f"  '{c2['messages'][1]['content'][:300]}...'")

# C4-1 format
with open("outputs/stimuli/run_1/prompts/C4-1.jsonl", "r", encoding="utf-8") as f:
    c4 = json.loads(f.readline())
print("\nC4-1 user message (first 300 chars):")
print(f"  '{c4['messages'][1]['content'][:300]}...'")

print("\n" + "=" * 70)
print("AUDIT 3: Valid comparisons — same format, same instruction types")
print("=" * 70)

# The VALID comparison: C2 vs C3 vs C4-1 (same format, same 15 types, 90 prompts each)
print("\nC2 vs C3 vs C4-1 (SAME format, SAME 15 types, 90 prompts × 3 runs each):")
for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    rates = {}
    for cond in ["C2", "C3", "C4-1"]:
        total = 0
        passed = 0
        for run in [1, 2, 3]:
            path = f"outputs/evaluations/{model}/{cond}_run{run}_eval.jsonl"
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        rec = json.loads(line)
                        s = rec.get("ifeval_strict")
                        if s is not None:
                            total += 1
                            if s:
                                passed += 1
            except FileNotFoundError:
                pass
        rates[cond] = passed / total if total else 0
    print(f"  {model}: C2={rates['C2']:.1%}  C3={rates['C3']:.1%}  C4-1={rates['C4-1']:.1%}  "
          f"(gradient: {rates['C2'] - rates['C4-1']:+.1%})")

print("\nC4-1 vs C4-3 vs C4-5 (SAME format, DIFFERENT type distributions!):")
for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    rates = {}
    for cond in ["C4-1", "C4-3", "C4-5"]:
        total = 0
        passed = 0
        for run in [1, 2, 3]:
            path = f"outputs/evaluations/{model}/{cond}_run{run}_eval.jsonl"
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        rec = json.loads(line)
                        s = rec.get("ifeval_strict")
                        if s is not None:
                            total += 1
                            if s:
                                passed += 1
            except FileNotFoundError:
                pass
        rates[cond] = passed / total if total else 0
    print(f"  {model}: C4-1={rates['C4-1']:.1%}  C4-3={rates['C4-3']:.1%}  C4-5={rates['C4-5']:.1%}")

print("\n" + "=" * 70)
print("AUDIT 4: Per-instruction-type compliance across C2/C3/C4-1")
print("(This is the valid within-instruction comparison)")
print("=" * 70)

for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    print(f"\n--- {model} ---")
    type_results = {}  # {instruction_type: {cond: [strict values]}}
    for cond in ["C2", "C3", "C4-1"]:
        for run in [1, 2, 3]:
            path = f"outputs/evaluations/{model}/{cond}_run{run}_eval.jsonl"
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        rec = json.loads(line)
                        iid = rec.get("instruction_id")
                        s = rec.get("ifeval_strict")
                        if iid and s is not None:
                            if iid not in type_results:
                                type_results[iid] = {}
                            if cond not in type_results[iid]:
                                type_results[iid][cond] = []
                            type_results[iid][cond].append(s)
            except FileNotFoundError:
                pass

    # Show types where there's a notable difference
    print(f"  {'Instruction Type':<45} {'C2':>6} {'C3':>6} {'C4-1':>6}  {'Drop?'}")
    for iid in sorted(type_results.keys()):
        vals = type_results[iid]
        rates = {}
        for c in ["C2", "C3", "C4-1"]:
            data = vals.get(c, [])
            rates[c] = sum(data) / len(data) if data else float("nan")
        drop = rates.get("C2", 0) - rates.get("C4-1", 0)
        marker = "  ← DROP" if drop > 0.05 else ("  ← RISE" if drop < -0.05 else "")
        print(f"  {iid:<45} {rates.get('C2',0):>5.0%} {rates.get('C3',0):>5.0%} {rates.get('C4-1',0):>5.0%}{marker}")
