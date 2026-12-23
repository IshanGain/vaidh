import json, sys
from pathlib import Path
root = Path(sys.argv[1])
pred = [json.loads(l) for l in open("artifacts/meeting_predictions_fine_tuned.jsonl", encoding="utf-8")]
spans = {}
for m in map(json.loads, open(root / "data/meetings/public_eval.jsonl", encoding="utf-8")):
    for i, s in enumerate(m["spans"]): spans[(m["meeting_id"], s["span_id"])] = (s, m["spans"][i - 1] if i else None)
for g, p in [("DOCUMENT_STATUS", "FACT"), ("DECISION", "OTHER"), ("DECISION", "ACTION_ITEM")]:
    print(f"\n=== gold {g} -> predicted {p} ===")
    for r in [r for r in pred if r["gold"] == g and r["pred"] == p][:3]:
        s, prev = spans[(r["meeting_id"], r["span_id"])]
        print(f"[{r['meeting_id']} {r['span_id']}] {s['speaker']}: {s['text'][:170]}")
        if prev: print(f"     previous span: {prev['speaker']}: {prev['text'][:110]}")