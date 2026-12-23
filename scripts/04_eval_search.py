"""Run Q01-Q10 through Sparse / Dense / Hybrid. Saves artifacts/search_eval.json. Dense is skipped if embeddings are missing."""
import argparse, json, sys, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
from vaidh.pdftext import native_page_text

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--no-dense", action="store_true"); a = ap.parse_args()
root = Path(a.root); P = load_passages("artifacts/passages.jsonl")
idx = Index(P, None if a.no_dense else "artifacts/dense.npy")
qs = [json.loads(l) for l in open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8")]
refs = {r["query_id"]: r["relevant_passages"] for r in map(json.loads, open(root / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8"))}
petition_q = petition_question(native_page_text(root / "data/matters/matter-a/petition.pdf", 1))
print("Q10 derived from petition:", petition_q)
res = {}
for q in qs:
    text = petition_q if q["query_id"] == "Q10" else q["question"]
    f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
    row = {"question": text, "filters": f}
    for name in ("sparse", "dense", "hybrid"):
        try:
            out, miss = getattr(idx, name)(text, f)
        except RuntimeError as e:
            row[name] = {"error": str(e)}; continue
        top = [P[i] for i, _ in out[:5]]
        row[name] = {**score_ranking([P[i] for i, _ in out], refs[q["query_id"]]),
                     "top5_docs": [p["document_id"] for p in top], "excluded_missing_metadata": int(miss)}
    res[q["query_id"]] = row
json.dump(res, open("artifacts/search_eval.json", "w"), indent=1)
for m in ("sparse", "dense", "hybrid"):
    ok = [r[m] for r in res.values() if "recall@5" in r[m]]
    if ok: print(f"{m:7s} Recall@5={statistics.mean(x['recall@5'] for x in ok):.3f}  MRR@5={statistics.mean(x['mrr@5'] for x in ok):.3f}  (n={len(ok)})")
for qid, r in res.items():
    print(qid, {m: (round(r[m]['recall@5'], 2), round(r[m]['mrr@5'], 2)) for m in ("sparse", "dense", "hybrid") if "recall@5" in r[m]})
