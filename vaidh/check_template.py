import json, sys, collections
root = sys.argv[1]
for split in ("train", "dev", "public_eval"):
    c = collections.Counter(); ex = []
    for m in map(json.loads, open(root + rf"\data\meetings\{split}.jsonl", encoding="utf-8")):
        for s in m["spans"]:
            if "we will use that approach" in s["text"].lower():
                c[s["label"]] += 1
                if len(ex) < 2: ex.append(s["text"][:90])
    print(split, dict(c), ex)