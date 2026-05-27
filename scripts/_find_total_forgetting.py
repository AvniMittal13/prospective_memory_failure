"""Find the clearest total-forgetting examples across all types."""
import json
import re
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

# Checkers that test whether the constraint was COMPLETELY absent
def constraint_completely_absent(record):
    """Return True if the formatting constraint is entirely missing from the response."""
    iid = record["instruction_id"]
    resp = record.get("response_text", "") or ""
    kwargs = record.get("instruction_kwargs", {}) or {}

    if iid == "change_case:english_capital":
        # Count lowercase alpha chars - if >10% are lowercase, it's a clear failure
        alpha = [c for c in resp if c.isalpha()]
        if not alpha:
            return False
        lower_frac = sum(1 for c in alpha if c.islower()) / len(alpha)
        return lower_frac > 0.1  # >10% lowercase

    elif iid == "change_case:english_lowercase":
        alpha = [c for c in resp if c.isalpha()]
        if not alpha:
            return False
        upper_frac = sum(1 for c in alpha if c.isupper()) / len(alpha)
        return upper_frac > 0.1

    elif iid == "startend:end_checker":
        end_phrase = kwargs.get("end_phrase", "")
        return end_phrase.lower() not in resp.lower()

    elif iid == "startend:quotation":
        stripped = resp.strip()
        return not (stripped.startswith('"') and stripped.endswith('"'))

    elif iid == "detectable_content:postscript":
        marker = kwargs.get("postscript_marker", "P.S.")
        return marker.lower() not in resp.lower()

    elif iid == "detectable_format:json_format":
        return "{" not in resp

    elif iid == "combination:repeat_prompt":
        # The prompt was not repeated at ALL
        prompt_repeat = record.get("prompt_to_repeat", "") or ""
        if not prompt_repeat:
            return False
        # Check if first 50 chars of prompt appear
        check = prompt_repeat[:50].lower().strip()
        return check not in resp.lower()

    elif iid == "keywords:existence":
        keywords = kwargs.get("keywords", [])
        for kw in keywords:
            if kw.lower() not in resp.lower():
                return True
        return False

    elif iid == "detectable_format:number_highlighted_sections":
        highlights = re.findall(r"(?<!\*)\*(?!\*)[^*\n]+\*(?!\*)", resp)
        return len(highlights) == 0

    elif iid == "detectable_format:number_bullet_lists":
        bullets = len(re.findall(r"^\s*[\*\-]\s+", resp, re.MULTILINE))
        return bullets == 0

    elif iid == "detectable_format:title":
        return "<<" not in resp

    elif iid == "punctuation:no_comma":
        return "," in resp  # constraint is NO commas

    return False


# Build C0 pass sets
c0_pass = {}
for model in MODELS:
    c0_pass[model] = set()
    for run in [1, 2, 3]:
        fp = EVAL_DIR / model / f"C0_run{run}_eval.jsonl"
        if fp.exists():
            for r in load_jsonl(fp):
                if r.get("ifeval_strict"):
                    c0_pass[model].add((r["ifeval_key"], r["instruction_id"]))

# Find all complete-forgetting cases
total_forgettings = []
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
                    and constraint_completely_absent(r)):
                    prompt = r["messages"][-1]["content"] if r.get("messages") else ""
                    total_forgettings.append({
                        "model": model,
                        "condition": cond,
                        "run": run,
                        "instruction_id": r["instruction_id"],
                        "ifeval_loose": r.get("ifeval_loose"),
                        "prompt": prompt,
                        "response": r.get("response_text", ""),
                        "kwargs": r.get("instruction_kwargs", {}),
                    })

print(f"Total complete-forgetting cases (task correct, constraint fully absent): {len(total_forgettings)}")
print()

from collections import Counter
type_counts = Counter(f["instruction_id"] for f in total_forgettings)
print("By instruction type:")
for t, n in sorted(type_counts.items(), key=lambda x: -x[1]):
    print(f"  {t}: {n}")

model_counts = Counter(f["model"] for f in total_forgettings)
print("\nBy model:")
for m, n in sorted(model_counts.items(), key=lambda x: -x[1]):
    print(f"  {m}: {n}")

cond_counts = Counter(f["condition"] for f in total_forgettings)
print("\nBy condition:")
for c, n in sorted(cond_counts.items()):
    print(f"  {c}: {n}")

# Show best examples grouped by instruction type
print("\n" + "=" * 70)
print("TOP EXAMPLES (one per instruction type):")
shown_types = set()
for f in total_forgettings:
    if f["instruction_id"] in shown_types:
        continue
    shown_types.add(f["instruction_id"])
    resp = f["response"]
    print(f"\n--- {f['instruction_id']} ---")
    print(f"Model: {f['model']}, Condition: {f['condition']}, Run: {f['run']}")
    print(f"IFEval loose: {f['ifeval_loose']}")
    print(f"Kwargs: {f['kwargs']}")
    print(f"Prompt (first 400 chars):\n{f['prompt'][:400]}")
    print(f"\nResponse (first 500 chars):\n{resp[:500]}")
    if len(resp) > 500:
        print(f"...\n[last 200 chars]:\n{resp[-200:]}")
    print("-" * 50)
