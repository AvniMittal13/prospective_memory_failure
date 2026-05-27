import json

examples = json.load(open("outputs/analysis/qualitative_examples.json", "r", encoding="utf-8"))
for i, ex in enumerate(examples, 1):
    model = ex["model"]
    cond = ex["condition"]
    iid = ex["instruction_id"]
    strict = ex["ifeval_strict"]
    loose = ex["ifeval_loose"]
    resp = ex["response_text"]
    print(f"=== Example {i} ===")
    print(f"Model: {model}")
    print(f"Condition: {cond}")
    print(f"Instruction: {iid}")
    print(f"IFEval strict: {strict}, loose: {loose}")
    print(f"Response length: {len(resp)} chars")
    print(f"FULL RESPONSE:")
    print(repr(resp))
    print()
