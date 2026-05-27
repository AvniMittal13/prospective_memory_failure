import json

# Check eval input_tokens vs response input_tokens for C4-5-nat
for model in ["o4-mini", "deepseek-v3.1", "llama-3.3-70b"]:
    eval_f = f"outputs/evaluations/{model}/C4-5-nat_run1_eval.jsonl"
    resp_f = f"outputs/responses/{model}/C4-5-nat_run1.jsonl"
    
    with open(eval_f, encoding="utf-8") as fh:
        evals = [json.loads(l) for l in fh]
    with open(resp_f, encoding="utf-8") as fh:
        resps = [json.loads(l) for l in fh]
    
    eval_inp = [r.get("input_tokens") for r in evals[:3]]
    resp_inp = [r.get("input_tokens") for r in resps[:3]]
    print(f"{model}:")
    print(f"  eval input_tokens (first 3): {eval_inp}")
    print(f"  resp input_tokens (first 3): {resp_inp}")
    print(f"  eval keys: {sorted(evals[0].keys())[:10]}")
    print()
