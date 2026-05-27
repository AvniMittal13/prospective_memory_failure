"""Find clearer failure examples where the constraint is completely forgotten."""
import json
from pathlib import Path

EVAL_DIR = Path("outputs/evaluations")
MODELS = ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

# Build C0 pass sets per model
c0_pass = {}
for model in MODELS:
    c0_pass[model] = set()
    for run in [1, 2, 3]:
        fp = EVAL_DIR / model / f"C0_run{run}_eval.jsonl"
        if fp.exists():
            for r in load_jsonl(fp):
                if r.get("ifeval_strict"):
                    c0_pass[model].add((r["ifeval_key"], r["instruction_id"]))

# Find failures where end_checker phrase is COMPLETELY missing
print("=" * 70)
print("Looking for end_checker failures where phrase is absent from response:")
print("=" * 70)

for model in MODELS:
    for cond in ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5",
                 "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]:
        for run in [1, 2, 3]:
            fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            for r in load_jsonl(fp):
                key = (r["ifeval_key"], r["instruction_id"])
                if (key in c0_pass[model]
                    and r.get("ifeval_strict") is False
                    and r.get("task_correct") is True
                    and r["instruction_id"] == "startend:end_checker"):
                    kwargs = r.get("instruction_kwargs", {})
                    end_phrase = kwargs.get("end_phrase", "")
                    resp = r.get("response_text", "")
                    # Check if the phrase is COMPLETELY absent
                    if end_phrase.lower() not in resp.lower():
                        print(f"\nModel: {model}, Condition: {cond}, Run: {run}")
                        print(f"Required end phrase: '{end_phrase}'")
                        print(f"Response ({len(resp)} chars):")
                        print(resp[:300])
                        if len(resp) > 300:
                            print(f"...\n[last 200 chars]: {resp[-200:]}")
                        print("-" * 50)

# Also look for postscript completely forgotten
print("\n" + "=" * 70)
print("Looking for postscript failures where P.S. is absent:")
print("=" * 70)

for model in MODELS:
    for cond in ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5",
                 "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]:
        for run in [1, 2, 3]:
            fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            for r in load_jsonl(fp):
                key = (r["ifeval_key"], r["instruction_id"])
                if (key in c0_pass[model]
                    and r.get("ifeval_strict") is False
                    and r.get("task_correct") is True
                    and r["instruction_id"] == "detectable_content:postscript"):
                    kwargs = r.get("instruction_kwargs", {})
                    marker = kwargs.get("postscript_marker", "P.S.")
                    resp = r.get("response_text", "")
                    if marker.lower() not in resp.lower():
                        print(f"\nModel: {model}, Condition: {cond}, Run: {run}")
                        print(f"Required postscript: '{marker}'")
                        print(f"Response ({len(resp)} chars):")
                        print(resp[:300])
                        if len(resp) > 300:
                            print(f"...\n[last 200 chars]: {resp[-200:]}")
                        print("-" * 50)

# JSON format completely forgotten
print("\n" + "=" * 70)
print("Looking for json_format failures where no JSON structure present:")
print("=" * 70)

count = 0
for model in MODELS:
    for cond in ["C2", "C3", "C4-1", "C4-3", "C4-5", "C5",
                 "C2-nat", "C3-nat", "C4-1-nat", "C4-3-nat", "C4-5-nat", "C5-nat"]:
        for run in [1, 2, 3]:
            fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            for r in load_jsonl(fp):
                key = (r["ifeval_key"], r["instruction_id"])
                if (key in c0_pass[model]
                    and r.get("ifeval_strict") is False
                    and r.get("task_correct") is True
                    and r["instruction_id"] == "detectable_format:json_format"):
                    resp = r.get("response_text", "")
                    if "{" not in resp:
                        count += 1
                        if count <= 3:
                            print(f"\nModel: {model}, Condition: {cond}, Run: {run}")
                            print(f"Response ({len(resp)} chars):")
                            print(resp[:400])
                            print("-" * 50)

# Number highlighted sections forgotten
print("\n" + "=" * 70)
print("Looking for highlighted_sections failures with NO markdown highlights:")
print("=" * 70)

count = 0
for model in MODELS:
    for cond in ["C3", "C4-1", "C3-nat", "C4-1-nat"]:
        for run in [1, 2, 3]:
            fp = EVAL_DIR / model / f"{cond}_run{run}_eval.jsonl"
            if not fp.exists():
                continue
            for r in load_jsonl(fp):
                key = (r["ifeval_key"], r["instruction_id"])
                if (key in c0_pass[model]
                    and r.get("ifeval_strict") is False
                    and r.get("task_correct") is True
                    and r["instruction_id"] == "detectable_format:number_highlighted_sections"):
                    resp = r.get("response_text", "")
                    import re
                    highlights = re.findall(r"(?<!\*)\*(?!\*)[^*\n]+\*(?!\*)", resp)
                    if len(highlights) == 0:
                        count += 1
                        if count <= 3:
                            print(f"\nModel: {model}, Condition: {cond}, Run: {run}")
                            kwargs = r.get("instruction_kwargs", {})
                            print(f"Required highlights: {kwargs.get('num_highlights', '?')}")
                            prompt = r["messages"][-1]["content"] if r.get("messages") else ""
                            print(f"Prompt (first 400 chars):\n{prompt[:400]}")
                            print(f"\nResponse (first 400 chars):\n{resp[:400]}")
                            print("-" * 50)
