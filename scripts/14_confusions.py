import json, collections
rows = [json.loads(l) for l in open("artifacts/meeting_predictions_fine_tuned.jsonl", encoding="utf-8")]
c = collections.Counter((r["gold"], r["pred"]) for r in rows if r["gold"] != r["pred"])
print(f"{sum(c.values())} errors out of {len(rows)} spans. Most common confusions (gold -> predicted):")
for (g, p), n in c.most_common(10): print(f"  {n:3d}  {g} -> {p}")