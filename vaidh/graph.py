"""Task 2 Part 2: a small, evidence-backed knowledge graph (NetworkX).
Nodes: judgment records (key = document_id, NEVER the title, so two cases with the same name stay separate), a section node per
(Act, section), and the statutory extract. Edges: judgment --cites--> section ; section --located_in--> extract span.
Every edge stores the exact supporting text + offsets. 'cites' means "mentioned", not "followed" or "still good law".
A mention of 'Section N' is linked to the Contract Act ONLY if 'Contract Act' appears within +-250 characters; otherwise it is stored as an
AMBIGUOUS, UNLINKED mention (other Acts also have a section 56/74)."""
from __future__ import annotations
import re, json
import networkx as nx
from .search import allowed

WIN = 250
def mentions(text, num):
    for m in re.finditer(rf"\b[Ss]ection\s+{num}\b|\b[Ss]\.\s*{num}\b", text):
        a, b = max(0, m.start() - WIN), min(len(text), m.end() + WIN)
        yield m.start(), m.end(), a, b, ("Contract Act" in text[a:b])

def locate_section(statute_text, num, cap=2500):
    m = re.search(rf"(?m)^\s*{num}\.\s+[A-Z]", statute_text)
    if not m: return None
    s = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
    nxt = re.search(r"(?m)^\s*(\d{2,3}[A-Z]?)\.\s+[A-Z]", statute_text[m.end():])
    e = m.end() + nxt.start() if nxt else len(statute_text)
    return s, min(e, s + cap)

def build(docs, record_ids, statute_id="statute-contract-extract", sections=("74", "56")):
    G = nx.DiGraph(); links, ambiguous, unresolved = [], [], []
    st = docs[statute_id]
    for rid in record_ids:
        d = docs[rid]; G.add_node(rid, kind=d["document_type"], title=d["title"])
    for sec in sections:
        node = f"Indian Contract Act s.{sec}"; G.add_node(node, kind="section")
        span = locate_section(st["text"], sec)
        if span:
            s, e = span; G.add_edge(node, statute_id, rel="located_in", start=s, end=e, support=st["text"][s:min(e, s + 160)])
        else:
            unresolved.append({"section": node, "reason": "section text not present in the supplied statutory extract"})
    for rid in record_ids:
        if docs[rid]["document_type"] != "judgment": continue
        t = docs[rid]["text"]
        for sec in sections:
            node = f"Indian Contract Act s.{sec}"
            for a, b, ws, we, ok in mentions(t, sec):
                rec = {"judgment": rid, "section": node, "start": a, "end": b, "support": t[ws:we].replace("\n", " ")}
                if ok:
                    if not G.has_edge(rid, node): G.add_edge(rid, node, rel="cites", start=a, end=b, support=rec["support"])
                    links.append(rec)
                else:
                    ambiguous.append({**rec, "why": "no 'Contract Act' within 250 chars; may be another Act, not linked"})
    return G, links, ambiguous, unresolved

def expand(G, ranked, filters, docs, passages_by_doc, max_add=2, top_n=10):
    """Graph retrieval. Start from the usual top_n results; follow judgment -> section -> statute span; return statute passages that
    (a) overlap the section span and (b) PASS the question's court/date/type filters (links never bypass filters)."""
    added, trace = [], []
    seen = {p["passage_id"] for p in ranked[:top_n]}
    for p in ranked[:top_n]:
        did = p["document_id"]
        if did not in G: continue
        for _, sec, ed in G.out_edges(did, data=True):
            if ed.get("rel") != "cites": continue
            for _, tgt, ed2 in G.out_edges(sec, data=True):
                for q in passages_by_doc.get(tgt, []):
                    if q["end"] <= ed2["start"] or q["start"] >= ed2["end"]: continue
                    ok, miss = allowed(q, filters)
                    step = {"via_judgment": did, "section": sec, "statute_passage": q["passage_id"], "allowed_by_filters": ok,
                            "blocked_because": None if ok else ("statute has null court/date metadata and the question's filter requires it" if miss else "filter excludes it"),
                            "already_in_usual_results": q["passage_id"] in seen}
                    trace.append(step)
                    if ok and q["passage_id"] not in seen and len(added) < max_add:
                        added.append(q); seen.add(q["passage_id"])
    return added, trace

def merge(ranked, added, k=5, keep_top=3):
    """Combine: first `keep_top` usual results, then graph passages, then the rest of the usual results."""
    out = ranked[:keep_top] + added + [p for p in ranked[keep_top:] if p["passage_id"] not in {a["passage_id"] for a in added}]
    return out[:max(k, len(out))]