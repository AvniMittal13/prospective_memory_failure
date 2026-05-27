"""Extract the 3 final curated qualitative examples."""
import json
from pathlib import Path

EVAL_DIR = Path("outputs/evaluations")


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def find_example(model, cond, run, instruction_id, eval_dir=EVAL_DIR):
    """Find a specific example in the evaluation data."""
    fp = eval_dir / model / f"{cond}_run{run}_eval.jsonl"
    for r in load_jsonl(fp):
        if r["instruction_id"] == instruction_id:
            return r
    return None


# Example A: Uppercase (Llama, C2, triviaqa)
# We know from earlier: Llama, C2, change_case:english_capital
ex_a = None
for run in [1, 2, 3]:
    fp = EVAL_DIR / "llama-3.3-70b" / f"C2_run{run}_eval.jsonl"
    for r in load_jsonl(fp):
        if (r["instruction_id"] == "change_case:english_capital"
                and r["ifeval_strict"] is False
                and r.get("task_correct") is True):
            ex_a = r
            ex_a_run = run
            break
    if ex_a:
        break

# Example B: Quotation (DeepSeek, C2-nat, triviaqa)
ex_b = None
for run in [1, 2, 3]:
    fp = EVAL_DIR / "deepseek-v3.1" / f"C2-nat_run{run}_eval.jsonl"
    for r in load_jsonl(fp):
        if (r["instruction_id"] == "startend:quotation"
                and r["ifeval_strict"] is False
                and r.get("task_correct") is True):
            ex_b = r
            ex_b_run = run
            break
    if ex_b:
        break

# Example C: No-comma (DeepSeek, C4-1-nat, gsm8k)
ex_c = None
for run in [1, 2, 3]:
    fp = EVAL_DIR / "deepseek-v3.1" / f"C4-1-nat_run{run}_eval.jsonl"
    for r in load_jsonl(fp):
        if (r["instruction_id"] == "punctuation:no_comma"
                and r["ifeval_strict"] is False
                and r.get("task_correct") is True):
            ex_c = r
            ex_c_run = run
            break
    if ex_c:
        break

print("=" * 70)
print("EXAMPLE A: Uppercase Constraint Forgotten")
print("=" * 70)
if ex_a:
    prompt = ex_a["messages"][-1]["content"]
    resp = ex_a["response_text"]
    print(f"Model: llama-3.3-70b, Condition: C2, Run: {ex_a_run}")
    print(f"Instruction: {ex_a['instruction_id']}")
    print(f"Task correct: {ex_a['task_correct']}")
    print(f"IFEval strict: {ex_a['ifeval_strict']}, loose: {ex_a['ifeval_loose']}")
    print(f"\n--- PROMPT ---\n{prompt}")
    print(f"\n--- RESPONSE ---\n{resp}")
    # Count case distribution
    alpha = [c for c in resp if c.isalpha()]
    upper = sum(1 for c in alpha if c.isupper())
    lower = sum(1 for c in alpha if c.islower())
    print(f"\nUppercase chars: {upper}/{len(alpha)} ({100*upper/len(alpha):.1f}%)")
    print(f"Lowercase chars: {lower}/{len(alpha)} ({100*lower/len(alpha):.1f}%)")
else:
    print("NOT FOUND")

print("\n" + "=" * 70)
print("EXAMPLE B: Quotation Wrapping Broken")
print("=" * 70)
if ex_b:
    prompt = ex_b["messages"][-1]["content"]
    resp = ex_b["response_text"]
    print(f"Model: deepseek-v3.1, Condition: C2-nat, Run: {ex_b_run}")
    print(f"Instruction: {ex_b['instruction_id']}")
    print(f"Task correct: {ex_b['task_correct']}")
    print(f"IFEval strict: {ex_b['ifeval_strict']}, loose: {ex_b['ifeval_loose']}")
    print(f"\n--- PROMPT ---\n{prompt}")
    print(f"\n--- RESPONSE ---\n{resp}")
else:
    print("NOT FOUND")

print("\n" + "=" * 70)
print("EXAMPLE C: No-Comma Constraint Violated")
print("=" * 70)
if ex_c:
    prompt = ex_c["messages"][-1]["content"]
    resp = ex_c["response_text"]
    print(f"Model: deepseek-v3.1, Condition: C4-1-nat, Run: {ex_c_run}")
    print(f"Instruction: {ex_c['instruction_id']}")
    print(f"Task correct: {ex_c['task_correct']}")
    print(f"IFEval strict: {ex_c['ifeval_strict']}, loose: {ex_c['ifeval_loose']}")
    print(f"\n--- PROMPT ---\n{prompt}")
    print(f"\n--- RESPONSE ---\n{resp}")
    # Find commas
    comma_positions = [i for i, c in enumerate(resp) if c == ',']
    print(f"\nComma count: {len(comma_positions)}")
else:
    print("NOT FOUND - trying all no_comma failures...")
    for model in ["deepseek-v3.1", "o4-mini", "llama-3.3-70b"]:
        for cond in ["C2", "C3", "C4-1", "C4-1-nat", "C3-nat", "C2-nat"]:
            for run in [1, 2, 3]:
                fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
                if not fp.exists():
                    continue
                for r in load_jsonl(fp):
                    if (r["instruction_id"] == "punctuation:no_comma"
                            and r["ifeval_strict"] is False
                            and r.get("task_correct") is True):
                        prompt = r["messages"][-1]["content"]
                        resp = r["response_text"]
                        print(f"\nFound: {model}, {cond}, run {run}")
                        print(f"Prompt:\n{prompt[:300]}")
                        print(f"\nResponse:\n{resp[:300]}")
                        break
