import json

for run in [1, 2, 3]:
    f = f"outputs/stimuli/run_{run}/prompts/C4-5-nat.jsonl"
    with open(f) as fh:
        records = [json.loads(l) for l in fh]
    print(f"Run {run}: {len(records)} prompts")
    r = records[0]
    msgs = r["messages"]
    print(f"  messages: {len(msgs)} parts")
    for i, m in enumerate(msgs):
        role = m["role"]
        content_len = len(m["content"])
        print(f"  msg[{i}] role={role} len={content_len} chars")
    print(f"  gold_answers: {len(r['gold_answers'])} items: {r['gold_answers']}")
    total_chars = sum(len(m["content"]) for m in msgs)
    print(f"  Total content chars: {total_chars}")
    print()
