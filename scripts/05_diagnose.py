"""Diagnose Task 2 misses (NOT for tuning)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
from vaidh.pdftext import native_page_text

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--no-dense", action="store_true"); a = ap.parse_args()
root = Path(a.root); P = load_passages("artifacts/passages.jsonl"); idx = Index(P, None if a.no_dense else "artifacts/dense.npy")
docs = {}
for l in open(root / "data/clean_corpus/documents.jsonl", encoding="utf-8"):
    d = json.loads(l); docs[d["document_id"]] = d
qs = [json.loads(l) for l in open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8")]
refs = {r["query_id"]: r["relevant_passages"] for r in map(json.loads, open(root / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8"))}
pq = petition_question(native_page_text(root / "data/matters/matter-a/petition.pdf", 1))
for q in qs:
    text = pq if q["query_id"] == "Q10" else q["question"]
    f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
    R = refs[q["query_id"]]
    info = []
    for r in R:
        d = docs[r["document_id"]]; ok, _ = allowed({"court": d["court"], "decision_date": d["decision_date"], "document_type": d["document_type"]}, f)
        info.append(f"{d['title'][:38]!r} date={d['decision_date']} passes_filter={ok}")
    print(f"\n{q['query_id']} refs={len(R)} | " + " ; ".join(info))
    methods = ["sparse"] + ([] if a.no_dense else ["dense", "hybrid"])
    for m in methods:
        out, _ = getattr(idx, m)(text, f, 100)
        ranked = [P[i] for i, _ in out]
        mrank = next((n for n, p in enumerate(ranked, 1) if any(matches(p, r) for r in R)), None)
        drank = next((n for n, p in enumerate(ranked, 1) if any(p["document_id"] == r["document_id"] for r in R)), None)
        rec20 = sum(any(matches(p, r) for p in ranked[:20]) for r in R) / len(R)
        print(f"   {m:7s} first_match_rank={mrank}  first_same_doc_rank={drank}  Recall@20={rec20:.2f}")