"""Task 1: split the supplied corpus into passages WITHOUT recleaning it.
Method: paragraph-aware windows. Paragraphs ('\n\n' blocks) are packed up to ~TARGET words so a
paragraph is never cut mid-way (keeps its local context); an over-long paragraph is split at
sentence ends. Every passage keeps (document_id, start, end) as zero-based end-exclusive
Unicode offsets into the UNCHANGED record text, plus the title/court/date for display.
"""
from __future__ import annotations
import json, re

TARGET, MAXW = 180, 260
_WORD = re.compile(r"\S+")

def _units(text):
    """Yield (start, end) of paragraph blocks; split very long blocks at sentence ends."""
    for m in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\s*\Z)", text, flags=re.S):
        s, e = m.start(), m.end()
        if len(_WORD.findall(text[s:e])) <= MAXW:
            yield s, e
        else:
            cur = s
            for sm in re.finditer(r"[.?!]\s+(?=[A-Z0-9(\"'])", text[s:e]):
                cut = s + sm.end()
                if len(_WORD.findall(text[cur:cut])) >= TARGET:
                    yield cur, s + sm.start() + 1; cur = cut
            if cur < e: yield cur, e

def chunk_document(doc: dict):
    text = doc["text"]; units = list(_units(text)); out = []
    cs = ce = None; n = 0
    for s, e in units:
        w = len(_WORD.findall(text[s:e]))
        if cs is not None and n + w > TARGET:
            out.append((cs, ce)); cs = None; n = 0
        if cs is None: cs = s
        ce = e; n += w
    if cs is not None: out.append((cs, ce))
    res = []
    for i, (s, e) in enumerate(out):
        res.append({"passage_id": f"{doc['document_id']}:{s}-{e}", "document_id": doc["document_id"],
                    "start": s, "end": e, "text": text[s:e], "text_sha256": doc["text_sha256"],
                    "title": doc["title"], "court": doc["court"], "decision_date": doc["decision_date"],
                    "document_type": doc["document_type"], "n": i})
    return res

def build_passages(documents_jsonl, out_jsonl):
    n_docs = n_words = n_pass = 0
    with open(documents_jsonl, encoding="utf-8") as f, open(out_jsonl, "w", encoding="utf-8") as g:
        for line in f:
            d = json.loads(line); n_docs += 1; n_words += len(_WORD.findall(d["text"]))
            for p in chunk_document(d):
                assert d["text"][p["start"]:p["end"]] == p["text"]
                g.write(json.dumps(p, ensure_ascii=False) + "\n"); n_pass += 1
    return {"records": n_docs, "words": n_words, "passages": n_pass}
