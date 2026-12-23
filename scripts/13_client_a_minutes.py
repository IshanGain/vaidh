"""Generate Client A's minutes from the MODEL'S PREDICTED roles (saved by 12_train_meeting.py). Gold labels are not read.
Run: python scripts/13_client_a_minutes.py --root "<pack>" [--model fine_tuned|initial]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.minutes import build_minutes, to_markdown
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--model", default="fine_tuned", choices=["fine_tuned", "initial"]); a = ap.parse_args()
pred = {(r["meeting_id"], r["span_id"]): (r["pred"], max(r["probs"])) for r in map(json.loads, open(f"artifacts/meeting_predictions_{a.model}.jsonl", encoding="utf-8"))}
m = next(x for x in map(json.loads, open(Path(a.root) / "data/meetings/public_eval.jsonl", encoding="utf-8")) if x["meeting_id"] == "matter-a-meeting")
spans = [{k: s[k] for k in ("span_id", "turn_id", "speaker", "text", "offset_start", "offset_end")} | {"role": pred[("matter-a-meeting", s["span_id"])][0], "conf": pred[("matter-a-meeting", s["span_id"])][1]} for s in m["spans"]]
M = build_minutes(spans); md = to_markdown(M, f"Client A preparation meeting - minutes ({a.model} predictions)")
Path("artifacts").mkdir(exist_ok=True); Path(f"artifacts/client_a_minutes_{a.model}.md").write_text(md, encoding="utf-8"); json.dump(M, open(f"artifacts/client_a_minutes_{a.model}.json", "w"), indent=1)
print(md)