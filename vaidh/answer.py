"""Task 2: extractive answer with citations. No generative model: sentences are SELECTED from retrieved passages, so every
statement is a verbatim source sentence with (document_id, absolute character offsets) and can be opened.
Also returns possibly-opposing evidence (heuristic cue words) and refuses when the sources do not cover the question."""
from __future__ import annotations
import re
from .search import tok

SPLIT = re.compile(r"(?<=[.;?!])\s+(?=[A-Z\"'(\[])")
OPPOSE = re.compile(r"\b(not|no|cannot|never|only if|unless|however|but|except|contrary|barred|invalid|void|fails?|failed|denied|rejected|bound to)\b", re.I)
# Party correspondence quoted in the facts is not the court's reasoning
NOISE = re.compile(r"\b(your|my) client\b|\bsubmitted to\b|\bplease\b|\bletter dated\b|\bI have\b", re.I)
# Wording that usually introduces a court's conclusion; used only to order sentences
HOLDING = re.compile(r"\b(we are of|we hold|it is (well )?settled|held that|amounts to|cannot thereafter|does not (preclude|bar)|will not (preclude|bar)|in our (view|opinion))\b", re.I)

def sentences(p):
    pos = 0
    for part in SPLIT.split(p["text"]):
        i = p["text"].find(part, pos); pos = i + len(part)
        yield part.strip(), p["start"] + i, p["start"] + i + len(part)

def _cov(q_terms, s_terms, idf):
    tot = sum(idf.get(t, 1.0) for t in q_terms) or 1.0
    return sum(idf.get(t, 1.0) for t in q_terms if t in s_terms) / tot

def _jac(a, b):
    return len(a & b) / max(1, len(a | b))

def cands_from(p, qt, idf):
    out = []
    for s, a, b in sentences(p):
        if len(s.split()) < 8: continue
        st = set(tok(s)); out.append({"text": re.sub(r"\s+", " ", s), "cov": _cov(qt, st, idf), "rank": -1, "terms": st, "passage_id": p["passage_id"],
                                       "document_id": p["document_id"], "title": p["title"], "start": a, "end": b, "oppose": False})
    return out

def answer(question, ranked, idf, k_pass=5, max_sent=5, min_cov=0.35, floor_cov=0.22, opposing_pool=10, graph_passages=None):
    """ranked: list of passage dicts in final order (the app passes Hybrid or Hybrid+reranker)."""
    qt = set(tok(question)); cands = []
    for r, p in enumerate(ranked[:opposing_pool]):
        for s, a, b in sentences(p):
            if not (8 <= len(s.split()) <= 90) or NOISE.search(s): continue
            st = set(tok(s))
            if len(qt & st) < 2: continue                                   # a sentence must share >=2 distinct question terms
            cands.append({"text": re.sub(r"\s+", " ", s), "cov": _cov(qt, st, idf), "rank": r, "terms": st, "passage_id": p["passage_id"],
                          "document_id": p["document_id"], "title": p["title"], "start": a, "end": b, "oppose": bool(OPPOSE.search(s))})
    seen = set().union(*[set(tok(p["text"])) for p in ranked[:k_pass]]) if ranked else set()
    term_cov = len(qt & seen) / max(1, len(qt))                              # share of question terms found anywhere in the top passages
    order = lambda c: (-((c["cov"] + (0.15 if HOLDING.search(c["text"]) else 0)) / (1 + 0.15 * c["rank"])), c["rank"])
    chosen = []
    for floor in (min_cov, floor_cov):                                       # relax the bar only if fewer than 3 sentences qualify
        if term_cov < 0.6 or len(chosen) >= 3: break
        for c in sorted([c for c in cands if c["rank"] < k_pass and c["cov"] >= floor], key=order):
            if len(chosen) == (max_sent if floor == min_cov else 3): break
            if any(_jac(c["terms"], x["terms"]) > 0.5 for x in chosen): continue
            if sum(x["passage_id"] == c["passage_id"] for x in chosen) >= 2: continue
            chosen.append(c)
    if len(chosen) < 2:
        return {"sufficient": False, "answer": "The supplied legal text does not contain enough on-topic material to answer this question reliably. "
                "Showing the closest passages only; do not rely on them as an answer.", "sentences": [], "against": [], "question_terms": sorted(qt), "term_coverage": round(term_cov, 2)}
    chosen.sort(key=lambda c: c["rank"])
    ids = {c["text"] for c in chosen}
    against = sorted([c for c in cands if c["oppose"] and c["cov"] >= floor_cov and c["text"] not in ids and
                      not any(_jac(c["terms"], x["terms"]) > 0.5 for x in chosen)], key=order)[:2]
    for c in chosen: c["kind"] = "search"
    for gp in (graph_passages or [])[:2]:                                    # graph-retrieved evidence: best sentence of each, cited and labelled
        best = max(cands_from(gp, qt, idf), key=lambda c: c["cov"], default=None)
        if best and best["cov"] > 0:
            best["kind"] = "graph (statute reached by following a cited section)"; chosen.append(best)
    txt = " ".join(f"{c['text']} [{i}]" for i, c in enumerate(chosen, 1))
    strip = lambda L: [{k: v for k, v in c.items() if k != "terms"} for c in L]
    return {"sufficient": True, "answer": txt, "sentences": strip(chosen), "against": strip(against), "question_terms": sorted(qt), "term_coverage": round(term_cov, 2),
            "note": "Extractive: each sentence is quoted from the cited source. These are what the sources say, not verified legal advice."}