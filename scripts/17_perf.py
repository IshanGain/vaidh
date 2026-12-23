"""Task 5: measure ONE optimisation. Change tested = a result cache (vaidh/cache.py) in front of the search step.
Same 10 public cases, same corpus (all 244 records / 1,000,000 words), same machine. Reports time, RAM, quality, and cache-key isolation.
Run: python scripts/17_perf.py --root "<pack>" [--method sparse|hybrid] [--repeats 3]   (needs: pip install psutil)"""
import argparse, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import *
from vaidh.cache import SearchCache, make_key
from vaidh.registry import sha256_file
from vaidh.pdftext import native_page_text
import psutil

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--method", default="hybrid", choices=["sparse", "dense", "hybrid"]); ap.add_argument("--repeats", type=int, default=3); a = ap.parse_args()
root = Path(a.root); proc = psutil.Process(); mib = lambda: proc.memory_info().rss / 2**20
P = load_passages("artifacts/passages.jsonl"); idx = Index(P, None if a.method == "sparse" else "artifacts/dense.npy")
qs = [json.loads(l) for l in open(root / "data/evaluation/retrieval_queries.jsonl", encoding="utf-8")]
refs = {r["query_id"]: r["relevant_passages"] for r in map(json.loads, open(root / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8"))}
pq = petition_question(native_page_text(root / "data/matters/matter-a/petition.pdf", 1))
cases = [(q["query_id"], pq if q["query_id"] == "Q10" else q["question"], {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}) for q in qs]
doc_hashes_a = [sha256_file(root / "data/matters/matter-a/petition.pdf"), sha256_file(root / "data/matters/matter-a/response_v1.pdf")]
doc_hashes_a2 = [sha256_file(root / "data/matters/matter-a/petition.pdf"), sha256_file(root / "data/matters/matter-a/response_v2.pdf")]
IDXV = f"{len(P)}p-{a.method}"
search = lambda q, f: [P[i] for i, _ in getattr(idx, a.method)(q, f, 100)[0]][:20]
search(*cases[0][1:])                                                    # warm-up (loads the embedding model); not timed
print(f"method={a.method}  passages={len(P)}  RAM before runs: {mib():.0f} MiB")

def run(cache=None, client="A", hashes=doc_hashes_a):
    times, out = [], {}
    for qid, q, f in cases:
        t = time.perf_counter()
        if cache is not None:
            k = make_key(client, hashes, a.method, q, f, IDXV); r = cache.get(k)
            if r is None: r = search(q, f); cache.put(k, r)
        else: r = search(q, f)
        times.append((time.perf_counter() - t) * 1000); out[qid] = r
    return times, out
def quality(out): 
    s = [score_ranking(out[qid], refs[qid]) for qid, _, _ in cases]
    return statistics.mean(x["recall@5"] for x in s), statistics.mean(x["mrr@5"] for x in s)

base = [run() for _ in range(a.repeats)]; ram_base = mib()
cache = SearchCache(); opt = [run(cache) for _ in range(a.repeats)]; ram_opt = mib()
bt = [t for ts, _ in base for t in ts]; first = opt[0][0]; warm = [t for ts, _ in opt[1:] for t in ts]
same = all([p["passage_id"] for p in base[0][1][q][:5]] == [p["passage_id"] for p in opt[-1][1][q][:5]] for q, _, _ in cases)
qb, qo = quality(base[0][1]), quality(opt[-1][1])
# isolation checks (no search needed): different client or different reply version must give a different key
c, f0 = cases[0][1], cases[0][2]
k_a = make_key("A", doc_hashes_a, a.method, c, f0, IDXV); k_b = make_key("B", [], a.method, c, f0, IDXV); k_a2 = make_key("A", doc_hashes_a2, a.method, c, f0, IDXV)
iso = {"client A vs B keys differ": k_a != k_b, "A with reply v1 vs v2 keys differ": k_a != k_a2, "client B lookup of A's cached query is a miss": cache.get(k_b) is None}
rows = [{"step": f"{a.method} search, 10 public cases, full corpus", "version": "baseline (no cache)", "runs": f"{a.repeats}x10", "mean ms/query": round(statistics.mean(bt), 1), "median ms/query": round(statistics.median(bt), 1), "RAM MiB (process RSS)": round(ram_base), "Recall@5": round(qb[0], 3), "MRR@5": round(qb[1], 3)},
        {"step": "same", "version": "with cache, first pass (all misses)", "runs": "1x10", "mean ms/query": round(statistics.mean(first), 1), "median ms/query": round(statistics.median(first), 1), "RAM MiB (process RSS)": "-", "Recall@5": round(qo[0], 3), "MRR@5": round(qo[1], 3)},
        {"step": "same", "version": "with cache, repeated requests (hits)", "runs": f"{a.repeats-1}x10", "mean ms/query": round(statistics.mean(warm), 3), "median ms/query": round(statistics.median(warm), 3), "RAM MiB (process RSS)": round(ram_opt), "Recall@5": round(qo[0], 3), "MRR@5": round(qo[1], 3)}]
for r in rows: print(r)
print("identical top-5 passages with and without cache:", same, "| cache hits/misses:", cache.hits, cache.misses)
print("isolation:", iso)
Path("artifacts").mkdir(exist_ok=True)
json.dump(rows, open("artifacts/perf.json", "w"), indent=1); json.dump({"identical_top5": same, "isolation": iso, "hits": cache.hits, "misses": cache.misses}, open("artifacts/perf_checks.json", "w"), indent=1)