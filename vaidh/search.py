"""Task 2: Sparse (BM25), Dense (bge-small embeddings) and Hybrid (Reciprocal Rank Fusion) over ALL passages.
Filters (court / decision_date_to / document_type) are applied BEFORE ranking; null = no filter.
A record with missing metadata is excluded only when a filter needs that field (and we count them)."""
from __future__ import annotations
import json, re, numpy as np
from pathlib import Path

_STOP = set("a an the of to in is are was were be by for on or and that this it as at with from which what when does do can how".split())
def tok(s): return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP]

def load_passages(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]

def allowed(p, f):
    """Return (ok, missing_metadata_flag)."""
    miss = False
    if f.get("court") is not None:
        if p["court"] is None: miss = True
        if p["court"] != f["court"]: return False, miss
    if f.get("document_type") is not None and p["document_type"] != f["document_type"]: return False, False
    if f.get("decision_date_to") is not None:
        if p["decision_date"] is None: return False, True
        if p["decision_date"] > f["decision_date_to"]: return False, False
    return True, False

class Index:
    def __init__(self, passages, dense_path=None, model_name="BAAI/bge-small-en-v1.5"):
        from rank_bm25 import BM25Okapi
        self.P = passages
        self.bm25 = BM25Okapi([tok(p["title"] + " " + p["text"]) for p in passages])
        self.E = np.load(dense_path) if dense_path and Path(dense_path).exists() else None
        self.model_name, self._model = model_name, None
    def _enc(self, q):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(["Represent this sentence for searching relevant passages: " + q],
                                  normalize_embeddings=True)[0]
    def mask(self, f):
        ok, miss = [], 0
        for p in self.P:
            a, m = allowed(p, f); ok.append(a); miss += (m and not a)
        return np.array(ok), miss
    def sparse(self, q, f, k=100):
        m, miss = self.mask(f); s = np.asarray(self.bm25.get_scores(tok(q))); s[~m] = -1e9
        idx = np.argsort(-s)[:k]; return [(int(i), float(s[i])) for i in idx if s[i] > -1e8], miss
    def dense(self, q, f, k=100):
        if self.E is None: raise RuntimeError("step=dense: embeddings not built (run scripts/03_build_indexes.py)")
        m, miss = self.mask(f); s = self.E @ self._enc(q); s[~m] = -1e9
        idx = np.argsort(-s)[:k]; return [(int(i), float(s[i])) for i in idx if s[i] > -1e8], miss
    def hybrid(self, q, f, k=100, rrf_k=60):
        """RRF: score = sum 1/(rrf_k + rank). Rank-based, so BM25 and cosine scales need no tuning."""
        sc = {}
        (sp, miss), (de, _) = self.sparse(q, f, k), self.dense(q, f, k)
        for lst in (sp, de):
            for r, (i, _) in enumerate(lst, 1): sc[i] = sc.get(i, 0) + 1 / (rrf_k + r)
        return sorted(sc.items(), key=lambda x: -x[1]), miss

def rrf(lists, rrf_k=60):
    sc = {}
    for lst in lists:
        for r, (i, _) in enumerate(lst, 1): sc[i] = sc.get(i, 0) + 1 / (rrf_k + r)
    return sorted(sc.items(), key=lambda x: -x[1])

# ---- matching rule (fixed before comparing methods) ----
def matches(p, ref, thr=0.5):
    """Same document + same text version, and the overlap covers >=50% of the reference span OR >=50% of the passage."""
    if p["document_id"] != ref["document_id"] or p["text_sha256"] != ref["text_sha256"]: return False
    ov = min(p["end"], ref["offset_end"]) - max(p["start"], ref["offset_start"])
    if ov <= 0: return False
    return ov / (ref["offset_end"] - ref["offset_start"]) >= thr or ov / (p["end"] - p["start"]) >= thr

def score_ranking(top_passages, refs, k=5):
    top = top_passages[:k]; hit = set(); first = None
    for rank, p in enumerate(top, 1):
        for j, r in enumerate(refs):
            if matches(p, r):
                hit.add(j); first = first or rank
    return {"recall@5": len(hit) / len(refs), "mrr@5": 1 / first if first else 0.0}

def petition_question(petition_text: str) -> str:
    """Derive a search question from the petition text itself (no typing, nothing hardcoded)."""
    from .pdftext import norm
    t = norm(petition_text)
    m = re.search(r"requests research on (whether .+?)(?:\. |$)", t)
    core = m.group(1) if m else None
    if core:
        core = re.sub(r"^whether\s+", "", core).rstrip(".")
        core = re.sub(r"\b(prevents|bars|defeats)\b", lambda m: m.group(1)[:-1], core)   # 3rd-person verb -> bare verb after "Can"
        return f"Can {core}?"
    return "What law governs the dispute described in this petition?"
