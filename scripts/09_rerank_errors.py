import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); root = Path(ap.parse_args().root)
P = load_passages("artifacts/passages.jsonl"); idx = Index(P, "artifacts/dense.npy")
qs = {q["query_id"]: q for q in map(json.loads, open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8"))}
refs = {r["query_id"]: r["relevant_passages"] for r in map(json.loads, open(root / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8"))}
tok = AutoTokenizer.from_pretrained("artifacts/reranker_A"); m = AutoModelForSequenceClassification.from_pretrained("artifacts/reranker_A").eval()
for qid in ("Q03", "Q07"):
    q = qs[qid]; f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
    pool = [P[i] for i, _ in idx.hybrid(q["question"], f, 100)[0][:20]]
    with torch.no_grad():
        enc = tok([q["question"]] * len(pool), [p["text"] for p in pool], truncation="only_second", max_length=320, padding=True, return_tensors="pt")
        s = m(**enc).logits.squeeze(-1).tolist()
    order = sorted(range(len(pool)), key=lambda i: -s[i])
    print("\n", qid, q["question"]); print("REFERENCE:", refs[qid][0]["exact_text"][:300].replace("\n", " "))
    for r, i in enumerate(order[:3], 1):
        print(f" rank{r} score={s[i]:.2f} match={any(matches(pool[i], x) for x in refs[qid])} | {pool[i]['text'][:300]!r}")
    print(" reference passage's reranked position:", next((r for r, i in enumerate(order, 1) if any(matches(pool[i], x) for x in refs[qid])), None))