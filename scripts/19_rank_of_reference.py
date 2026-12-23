"""Where does a query's reference passage sit in the Hybrid top-20 pool and after each reranker (Z untrained, A, B)?
Run: python scripts/19_rank_of_reference.py "<pack>" [Q03]   (read-only error analysis; changes no model)"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
root = Path(sys.argv[1]); qid = sys.argv[2] if len(sys.argv) > 2 else "Q03"
P = load_passages("artifacts/passages.jsonl"); idx = Index(P, "artifacts/dense.npy")
q = {x["query_id"]: x for x in map(json.loads, open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8"))}[qid]
refs = {r["query_id"]: r["relevant_passages"] for r in map(json.loads, open(root / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8"))}[qid]
f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
pool = [P[i] for i, _ in idx.hybrid(q["question"], f, 100)[0][:20]]
pos = lambda ranked: next((r for r, p in enumerate(ranked, 1) if any(matches(p, x) for x in refs)), None)
print(qid, q["question"][:100]); print("reference position in Hybrid pool (1 = best):", pos(pool))
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
for name, d in (("Z untrained", BASE), ("A", "artifacts/reranker_A"), ("B", "artifacts/reranker_B")):
    tk = AutoTokenizer.from_pretrained(d); m = AutoModelForSequenceClassification.from_pretrained(d, **({"num_labels": 1} if d == BASE else {})).eval()
    with torch.no_grad(): s = m(**tk([q["question"]] * len(pool), [p["text"] for p in pool], truncation="only_second", max_length=320, padding=True, return_tensors="pt")).logits.squeeze(-1).tolist()
    ranked = [pool[i] for i in sorted(range(len(pool)), key=lambda i: -s[i])]; print(f"after reranker {name}: position {pos(ranked)} of {len(pool)}")