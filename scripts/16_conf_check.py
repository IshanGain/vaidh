import json
want = {"S001": "OTHER", "S022": "OTHER", "S014": "DECISION", "S025": "DECISION", "S035": "OTHER", "S045": "RECOMMENDATION"}
for r in map(json.loads, open("artifacts/meeting_predictions_fine_tuned.jsonl", encoding="utf-8")):
    if r["meeting_id"] == "matter-a-meeting" and r["span_id"] in want:
        print(r["span_id"], "gold:", r["gold"], "| predicted:", r["pred"], "| confidence:", round(max(r["probs"]), 2))