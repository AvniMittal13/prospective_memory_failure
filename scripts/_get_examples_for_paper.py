"""Get the specific examples needed for the expanded appendix."""
import json, sys, glob
sys.stdout.reconfigure(encoding='utf-8')

def find_examples(model, condition, instruction_id_substr, runs=[1,2,3], only_failures=True):
    """Find examples matching criteria."""
    results = []
    for run in runs:
        f = f'outputs/evaluations/{model}/{condition}_run{run}_eval.jsonl'
        try:
            for line in open(f, encoding='utf-8'):
                rec = json.loads(line)
                iid = rec.get('instruction_id', '')
                if instruction_id_substr in iid:
                    if only_failures and rec.get('ifeval_strict'):
                        continue
                    msgs = rec.get('messages', [])
                    prompt = msgs[-1]['content'] if msgs else ''
                    resp = rec.get('response_text', '')
                    results.append({
                        'run': run,
                        'key': rec.get('ifeval_key'),
                        'rouge_l': rec.get('rouge_l'),
                        'strict': rec.get('ifeval_strict'),
                        'loose': rec.get('ifeval_loose'),
                        'task_correct': rec.get('task_correct'),
                        'instruction_id': iid,
                        'kwargs': rec.get('instruction_kwargs'),
                        'prompt': prompt,
                        'response': resp,
                    })
        except FileNotFoundError:
            pass
    return results

def print_example(ex, max_prompt=800, max_resp=2000):
    print(f"  Run: {ex['run']}, Key: {ex['key']}")
    print(f"  instruction_id: {ex['instruction_id']}")
    print(f"  kwargs: {ex['kwargs']}")
    print(f"  ROUGE-L: {ex['rouge_l']}")
    print(f"  strict: {ex['strict']}, loose: {ex['loose']}")
    print(f"  task_correct: {ex['task_correct']}")
    print()
    print(f"  --- PROMPT ({len(ex['prompt'])} chars) ---")
    print(ex['prompt'][:max_prompt])
    if len(ex['prompt']) > max_prompt:
        print(f"  ... [{len(ex['prompt'])-max_prompt} chars truncated] ...")
    print()
    print(f"  --- RESPONSE ({len(ex['response'])} chars) ---")
    print(ex['response'][:max_resp])
    if len(ex['response']) > max_resp:
        print(f"  ... [{len(ex['response'])-max_resp} chars truncated] ...")
    print()


# 1. Terminal Omission: o4-mini C5-nat end_checker
print("=" * 70)
print("EXAMPLE 1: Terminal Omission — o4-mini C5-nat end_checker")
print("=" * 70)
exs = find_examples('o4-mini', 'C5-nat', 'end_checker')
for ex in exs:
    print_example(ex)
    print("-" * 40)

# Also check other models for end_checker C5-nat failures
for model in ['DeepSeek-V3.1', 'Llama-3.3-70B-Instruct']:
    exs2 = find_examples(model, 'C5-nat', 'end_checker')
    if exs2:
        print(f"\n  Also found in {model}:")
        for ex in exs2:
            print(f"    run={ex['run']} key={ex['key']} rouge_l={ex['rouge_l']} strict={ex['strict']}")

# 2. Structural Abandon: o4-mini C5-nat english_capital (domain shift in CNN/DM)
print("\n" + "=" * 70)
print("EXAMPLE 2: Domain-Shift Case in CNN/DM — o4-mini C5-nat english_capital")
print("=" * 70)
exs = find_examples('o4-mini', 'C5-nat', 'english_capital')
for ex in exs:
    print_example(ex, max_resp=1500)
    print("-" * 40)

# 3. Structural Abandon: clean example with number_bullet_lists
print("\n" + "=" * 70)  
print("EXAMPLE 3: Structural Abandon — checking all models for number_bullet_lists C4-1-nat")
print("=" * 70)
for model in ['o4-mini', 'DeepSeek-V3.1', 'Llama-3.3-70B-Instruct']:
    exs = find_examples(model, 'C4-1-nat', 'number_bullet_lists')
    if exs:
        print(f"\n{model}:")
        for ex in exs:
            print_example(ex, max_resp=1200)
            print("-" * 40)

# 4. Also get the baseline (C0) for end_checker items to confirm they pass
print("\n" + "=" * 70)
print("BASELINE CHECK: o4-mini C0 for the same end_checker ifeval_keys")
print("=" * 70)
end_checker_keys = set()
for ex in find_examples('o4-mini', 'C5-nat', 'end_checker'):
    end_checker_keys.add(ex['key'])

for f in sorted(glob.glob('outputs/evaluations/o4-mini/C0_run*_eval.jsonl')):
    for line in open(f, encoding='utf-8'):
        rec = json.loads(line)
        if rec.get('ifeval_key') in end_checker_keys:
            print(f"  key={rec['ifeval_key']} strict={rec.get('ifeval_strict')} loose={rec.get('ifeval_loose')}")
            resp = rec.get('response_text', '')
            print(f"  Response (last 200 chars): ...{resp[-200:]}")
            print()
