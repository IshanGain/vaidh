"""Task 3 public evaluation (run ONCE, after 07 froze both models). Same Hybrid pool (top 20) for both rerankers.
Compares first-5 of: Hybrid original order, Hybrid + untrained reranker (Z, zero-shot reference), Hybrid + reranker A, Hybrid + reranker B -> Recall@5 and MRR@5 (matching rule from vaidh/search.py)."""
import argparse, json, sys, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
from vaidh.pdftext import native_page_text

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args(); root = Path(a.root)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
P = load_passages("artifacts/passages.jsonl"); idx = Index(P, "artifacts/dense.npy")
qs = [json.loads(l) for l in open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8")]
refs = {r["query_id"]: r["relevant_passages"] for r in map(json.loads, open(root / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8"))}
pq = petition_question(native_page_text(root / "data/matters/matter-a/petition.pdf", 1))
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
models = {"Z": (AutoTokenizer.from_pretrained(BASE), AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).eval())}   # Z = untrained (zero-shot) reference
for k in ("A", "B"):
    d = f"artifacts/reranker_{k}"; models[k] = (AutoTokenizer.from_pretrained(d), AutoModelForSequenceClassification.from_pretrained(d).eval())
def score(k, q, ps):
    tok, m = models[k]; out = []
    with torch.no_grad():
        for i in range(0, len(ps), 16):
            enc = tok([q] * len(ps[i:i + 16]), [p["text"] for p in ps[i:i + 16]], truncation="only_second", max_length=320, padding=True, return_tensors="pt")
            out += m(**enc).logits.squeeze(-1).tolist()
    return out
res = {}
for q in qs:
    text = pq if q["query_id"] == "Q10" else q["question"]; f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
    pool = [P[i] for i, _ in idx.hybrid(text, f, 100)[0][:20]]                     # up to 20 Hybrid candidates; known positives are never inserted
    row = {"pool_size": len(pool), "hybrid": score_ranking(pool, refs[q["query_id"]]), "reference_in_pool": score_ranking(pool, refs[q["query_id"]], k=20)["recall@5"]}
    for k in ("Z", "A", "B"):
        s = score(k, text, pool); order = sorted(range(len(pool)), key=lambda i: -s[i]); ranked = [pool[i] for i in order]
        row[f"hybrid+{k}"] = {**score_ranking(ranked, refs[q["query_id"]]), "top5_docs": [p["document_id"] for p in ranked[:5]], "scores_top5": [round(s[i], 3) for i in order[:5]]}
    res[q["query_id"]] = row
json.dump(res, open("artifacts/rerank_eval.json", "w"), indent=1)
for m in ("hybrid", "hybrid+Z", "hybrid+A", "hybrid+B"):
    print(f"{m:9s} Recall@5={statistics.mean(r[m]['recall@5'] for r in res.values()):.3f}  MRR@5={statistics.mean(r[m]['mrr@5'] for r in res.values()):.3f}  (n={len(res)})")
print("reference inside 20-pool (Recall@20):", round(statistics.mean(r["reference_in_pool"] for r in res.values()), 3))
for q, r in res.items(): print(q, {m: (round(r[m]['recall@5'], 2), round(r[m]['mrr@5'], 2)) for m in ("hybrid", "hybrid+Z", "hybrid+A", "hybrid+B")}, "pool", r["pool_size"])