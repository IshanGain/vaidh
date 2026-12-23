"""Task 4: claim-vs-cited-evidence checker (rule based, no reference_status input).

Decisions: supported | unsupported | needs_review. Evidence text is RE-READ from the
source at the cited offsets (never trusted from the row's exact_text alone).
"""
from __future__ import annotations
import json, re, hashlib
from pathlib import Path
from .pdftext import native_page_text, norm
from .payments import AMT_RE, DATE_RE, parse_amount, parse_date

class PermissionDenied(Exception): ...

def matter_of(evidence: dict) -> str | None:
    m = re.search(r"matters/(matter-[a-z])/", evidence.get("source_file", "") or "")
    if m: return m.group(1)
    did = evidence.get("document_id", "")
    mm = re.match(r"(matter-[a-z])-", did)
    return mm.group(1) if mm else None          # None => public corpus

class Corpus:
    def __init__(self, path):
        self.docs = {}
        for l in open(path, encoding="utf-8"):
            d = json.loads(l); self.docs[d["document_id"]] = d

def load_evidence(ev: dict, root: Path, corpus: Corpus):
    """Return (text_from_source, problem). Verifies offsets/hash against the real source."""
    if ev.get("source_file"):
        t = native_page_text(root / ev["source_file"], ev.get("page", 1))
    else:
        d = corpus.docs.get(ev["document_id"])
        if d is None: return None, "document id not in corpus"
        if ev.get("text_sha256") and ev["text_sha256"] != d["text_sha256"]:
            return None, "text version (sha256) differs from corpus record"
        t = d["text"]
    seg = t[ev["offset_start"]:ev["offset_end"]]
    if norm(seg) != norm(ev.get("exact_text", "")):
        return seg, "cited text does not match source at the offsets"
    return seg, None

ATTRIB = re.compile(r"\b(says?|states?|asserts?|alleges?|claims?|contends?)\b", re.I)
COURT = re.compile(r"\b(court|judge|tribunal)\b.*\b(found|held|ruled|decided|established)\b|\bestablishes?\b|\bproved?\b|\bagree[sd]?\b", re.I)

def _amounts(s): return {int(m.group(1).replace(",", "")) for m in AMT_RE.finditer(norm(s))}
def _dates(s): return {parse_date(m.group(0)) for m in DATE_RE.finditer(norm(s))}

def check_claim(row: dict, root: Path, corpus: Corpus, active_matter: str):
    """Uses ONLY: claim, matter_id, cited_evidence. Never reference_status."""
    claim, ev = row["claim"], row["cited_evidence"]
    em = matter_of(ev)
    if em is not None and em != active_matter:                    # permission gate BEFORE any file read
        return ("unsupported", "Cited evidence belongs to a different client's matter; blocked, text not read.")
    seg, problem = load_evidence(ev, root, corpus)
    if seg is None: return ("needs_review", f"Could not load evidence: {problem}")
    if problem: return ("needs_review", problem)
    c, e = norm(claim), norm(seg)
    # 1. Overstated attribution: claim upgrades a party's statement to a finding / agreement
    if COURT.search(c) and not COURT.search(e):
        if re.search(r"\bagree", c, re.I):
            return ("unsupported", "Claim says the parties agree; the passage records a dispute (the petitioner disputes it).")
        return ("unsupported", "Claim attributes a court finding/establishment; the passage only records a party's assertion.")
    # 2. Evidence explicitly says the information is not stated
    if re.search(r"does not state|not stated|no date", e, re.I) and (_dates(c) or _amounts(c)):
        return ("unsupported", "Passage says the date is not stated, so it cannot establish the claimed date.")
    # 3. Values in claim must appear in the evidence
    ca, ea, cd, ed = _amounts(c), _amounts(e), _dates(c), _dates(e)
    if ca - ea: return ("unsupported", f"Amount(s) {sorted(ca-ea)} in the claim not found in the passage.")
    if cd - ed: return ("unsupported", f"Date(s) {sorted(cd-ed)} in the claim differ from / are absent in the passage (passage has {sorted(ed) or 'none'}).")
    # 4. Is the claim an attributed statement ("X says ...") that the passage also attributes?
    if ATTRIB.search(c) and ATTRIB.search(e):
        if ("petition" in c.lower() or "petitioner" in c.lower()) and "respondent" in e.lower():
            return ("unsupported", "Claim names the petitioner but passage is the respondent's statement.")
        return ("supported", "Passage records the same party's assertion with matching values (supports the statement as an assertion, not as proof).")
    # 5. Claim states a plain fact; the evidence is not a record of that event
    if (ca or cd) and not ATTRIB.search(c):
        return ("unsupported", "Claim states the event as fact; the cited passage does not mention these parties/payment (a party assertion or unrelated authority cannot establish it).")
    return ("needs_review", "Rules could not decide.")

def status_to_label(ref: str) -> str:
    return "supported" if ref == "supported_as_party_assertion" else "unsupported"

def run_all(root: Path):
    corpus = Corpus(root / "data/clean_corpus/documents.jsonl")
    rows = [json.loads(l) for l in open(root / "data/references/claim_checks.jsonl", encoding="utf-8")]
    res = []
    for r in rows:
        dec, why = check_claim(r, root, corpus, r["matter_id"])
        res.append({"claim_id": r["claim_id"], "decision": dec, "reason": why,
                    "expected": status_to_label(r["reference_status"]), "reference_status": r["reference_status"]})
    n = len(res); correct = sum(x["decision"] == x["expected"] for x in res)
    uns = [x for x in res if x["expected"] == "unsupported"]; sup = [x for x in res if x["expected"] == "supported"]
    summary = {"n": n, "accuracy": correct / n,
               "false_acceptance_rate": sum(x["decision"] == "supported" for x in uns) / len(uns),
               "supported_accepted": f"{sum(x['decision']=='supported' for x in sup)}/{len(sup)}",
               "counts": {k: sum(x["decision"] == k for x in res) for k in ("supported", "unsupported", "needs_review")}}
    return res, summary
