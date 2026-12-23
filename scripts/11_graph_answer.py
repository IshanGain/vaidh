"""Same answer feature with graph retrieval OFF and ON. Case: Q03's question. Run (a) with the question's own filters (graph blocked by missing
court/date metadata -> no change) and (b) as an UNFILTERED search, to show what the graph adds when no filter blocks the statute."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
from vaidh import graph as g
from vaidh.answer import answer
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--method", default="hybrid", choices=["sparse", "hybrid"]); a = ap.parse_args()
root = Path(a.root); P = load_passages("artifacts/passages.jsonl"); idx = Index(P, None if a.method == "sparse" else "artifacts/dense.npy")
docs = {}
for l in open(root / "data/clean_corpus/documents.jsonl", encoding="utf-8"):
    d = json.loads(l); docs[d["document_id"]] = d
byd = {}
for p in P: byd.setdefault(p["document_id"], []).append(p)
gj = json.load(open("artifacts/graph.json")); G, *_ = g.build(docs, gj["record_ids"])
qs = {q["query_id"]: q for q in map(json.loads, open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8"))}
q = qs["Q03"]; text = q["question"]
for label, f in (("WITH the question's filters", {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}), ("UNFILTERED (demonstration)", {})):
    ranked = [P[i] for i, _ in getattr(idx, a.method)(text, f, 100)[0]][:20]
    added, trace = g.expand(G, ranked, f, docs, byd)
    print(f"\n######## {label}: filters={f}\n graph-added passages: {[p['passage_id'] for p in added]}")
    for t in trace[:3]: print("  path:", t["via_judgment"], "->", t["section"], "->", t["statute_passage"], "| allowed:", t["allowed_by_filters"], "|", t["blocked_because"] or ("already in usual results" if t["already_in_usual_results"] else "NEW evidence"))
    for name, rk in (("graph OFF", ranked), ("graph ON", g.merge(ranked, added))):
        out = answer(text, ranked, idx.bm25.idf, graph_passages=added if name == "graph ON" else None)
        print(f"\n  [{name}] sufficient={out['sufficient']}")
        for i, s in enumerate(out["sentences"], 1): print(f"   [{i}] ({s['document_id'][-8:]} {s['start']}-{s['end']}) {'**GRAPH** ' if s['kind'].startswith('graph') else ''}{s['text'][:140]}")
        print("  top5 doc ids:", [p["document_id"][-8:] for p in rk[:5]])