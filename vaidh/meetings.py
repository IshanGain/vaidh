"""Task 4: data loading, context windows and metrics for the semantic-role classifier."""
from __future__ import annotations
import json
from pathlib import Path

LABELS = ["OTHER", "FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION", "DOCUMENT_STATUS", "ACTION_ITEM",
          "DECISION", "RECOMMENDATION", "OPEN_QUESTION", "RISK", "SCHEDULED_EVENT", "DEADLINE"]      # ids 0..11 as in label_schema.json
L2I = {l: i for i, l in enumerate(LABELS)}
BEFORE, AFTER = 3, 2            # context rule, identical for the initial and the fine-tuned model

def load_split(root, split, skip_missing=False):   # skip_missing is for testing with a partial copy only
    root = Path(root); rows = [json.loads(l) for l in open(root / "data/meetings" / f"{split}.jsonl", encoding="utf-8")]
    out = []
    for m in rows:
        if skip_missing and not (root / m["source_file"]).exists(): continue
        t = (root / m["source_file"]).read_text(encoding="utf-8")
        for s in m["spans"]: assert t[s["offset_start"]:s["offset_end"]] == s["text"], f"offset mismatch {m['meeting_id']} {s['span_id']}"
        out.append({"meeting_id": m["meeting_id"], "source_file": m["source_file"], "spans": m["spans"]})
    return out

def examples(meetings, with_labels=True):
    """One example per span. Model input = speaker + span text, plus neighbouring spans as context. NO gold labels, origin or split fields are used."""
    ex = []
    for m in meetings:
        sp = m["spans"]
        for i, s in enumerate(sp):
            fmt = lambda x: f"{x['speaker']}: {x['text']}"
            prev = " | ".join(fmt(x) for x in sp[max(0, i - BEFORE):i]); nxt = " | ".join(fmt(x) for x in sp[i + 1:i + 1 + AFTER])
            ex.append({"meeting_id": m["meeting_id"], "span_id": s["span_id"], "turn_id": s["turn_id"], "text_a": fmt(s),
                       "text_b": f"BEFORE: {prev} AFTER: {nxt}", "label": L2I[s["label"]] if with_labels else None})
    return ex

def per_class(y_true, y_pred):
    rows = []
    for c, name in enumerate(LABELS):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c); fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0                      # 0 when undefined
        rows.append({"label": name, "precision": prec, "recall": rec, "f1": f1, "support": tp + fn, "predicted": tp + fp})
    return rows

def macro_f1(y_true, y_pred): return sum(r["f1"] for r in per_class(y_true, y_pred)) / len(LABELS)
def micro_f1(y_true, y_pred): return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)