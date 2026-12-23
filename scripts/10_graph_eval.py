"""Graph off vs on for three cases (Q03, Q07, Q09). Uses ONE fixed retrieval method for both (default hybrid; --method sparse works without embeddings)."""
import argparse, json, sys, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
from vaidh import graph as g

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--method", default="hybrid", choices=["sparse", "dense", "hybrid"]); a = ap.parse_args()
root = Path(a.root); P = load_passages("artifacts/passages.jsonl"); idx = Index(P, None if a.method == "sparse" else "artifacts/dense.npy")
docs = {}
for l in open(root / "data/clean_corpus/documents.jsonl", encoding="utf-8"):
    d = json.loads(l); docs[d["document_id"]] = d
byd = {}
for p in P: byd.setdefault(p["document_id"], []).append(p)
qs = {q["query_id"]: q for q in map(json.loads, open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8"))}
refs = {r["query_id"]: r["relevant_passages"] for r in map(json.loads, open(root / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8"))}
CASES = ["Q03", "Q07", "Q09"]
# record selection: judgments that mention s.74 or s.56 (found by scanning the corpus text) + each case's reference judgment + the statute extract
cand = {i for i, d in docs.items() if d["document_type"] == "judgment" and (any(True for _ in g.mentions(d["text"], "74")) or any(True for _ in g.mentions(d["text"], "56")))}
cand |= {p["document_id"] for c in CASES for p in refs[c]}
# keep it small (10-15): rank by number of s.74/s.56 mentions, keep top 11 judgments, plus the statute extract
score = lambda i: sum(1 for _ in g.mentions(docs[i]["text"], "74")) + sum(1 for _ in g.mentions(docs[i]["text"], "56"))
must = {p["document_id"] for c in CASES for p in refs[c]}
J = sorted(must) + [i for i in sorted(cand - must, key=lambda i: -score(i)) if docs[i]["document_type"] == "judgment"][:11 - len(must - {"statute-contract-extract"})]
ids = list(dict.fromkeys(J + ["statute-contract-extract"]))[:15]
G, links, amb, unres = g.build(docs, ids)
print(f"graph records ({len(ids)}):", [(i, docs[i]['title'][:26]) for i in ids])
print(f"cites links={len(links)} (judgment-section pairs={sum(1 for _,_,d in G.edges(data=True) if d['rel']=='cites')}), ambiguous unlinked mentions={len(amb)}, unresolved={unres}")
by_title = {}
for i in ids: by_title.setdefault(docs[i]["title"].split(' vs ')[0][:30] + ' vs ' + docs[i]["title"].split(' vs ')[-1][:12], []).append(i)
print("same-title records kept separate:", {t: v for t, v in by_title.items() if len(v) > 1})
json.dump({"record_ids": ids, "links": links, "ambiguous": amb, "unresolved": unres}, open("artifacts/graph.json", "w"), indent=1)
res = {}
for c in CASES:
    q = qs[c]; f = {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}
    ranked = [P[i] for i, _ in getattr(idx, a.method)(q["question"], f, 100)[0]][:20]
    added, trace = g.expand(G, ranked, f, docs, byd)
    off = score_ranking(ranked, refs[c]); on = score_ranking(g.merge(ranked, added), refs[c])
    res[c] = {"off": off, "on": on, "graph_added": [p["passage_id"] for p in added], "trace": trace[:4]}
    print(f"\n{c} filters={f}\n  off={off}  on={on}  graph_added={[p['passage_id'][-22:] for p in added]}")
    for t in trace[:2]: print("   path:", t["via_judgment"][-8:], "->", t["section"], "->", t["statute_passage"][-22:], "| allowed:", t["allowed_by_filters"], "|", t["blocked_because"] or ("already in usual results" if t["already_in_usual_results"] else "new"))
    if not trace: print("   no graph path from the usual top-10 (no cited-section link reached the statute)")
for k in ("recall@5", "mrr@5"):
    print(f"AVG {k}: off={statistics.mean(r['off'][k] for r in res.values()):.3f} on={statistics.mean(r['on'][k] for r in res.values()):.3f}")
json.dump(res, open("artifacts/graph_eval.json", "w"), indent=1)