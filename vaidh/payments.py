"""Task 4 part 1: dynamic extraction of payment status / amount / date from a document.
Nothing here knows the supplied numbers; values come from the selected PDF text only.
"""
from __future__ import annotations
import re
from datetime import datetime
from .pdftext import native_page_text, norm

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
AMT_RE = re.compile(r"(?:INR|Rs\.?|₹)\s?([\d,]+(?:\.\d+)?)")
DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({MONTHS})\s+(\d{{4}})\b")

def sentences(text: str):
    """Yield (sentence, start, end) with offsets into `text` (same offsets as the reference)."""
    # Split on '.' followed by whitespace + capital/paragraph label; keep 'INR 80,000.' intact.
    for m in re.finditer(r"[^.]+?(?:\.(?=\s|$)|$)", text, flags=re.S):
        s = m.group(0)
        lead = len(s) - len(s.lstrip())
        st, en = m.start() + lead, m.end()
        if s.strip():
            yield text[st:en], st, en

def parse_amount(s: str):
    m = AMT_RE.search(s)
    return int(m.group(1).replace(",", "").split(".")[0]) if m else None

def parse_date(s: str):
    m = DATE_RE.search(s)
    if not m: return None
    return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").date().isoformat()

PAID_CUE = re.compile(r"\b(paid|payment|received|receipt|remains? unpaid)\b", re.I)
FULL = re.compile(r"completed in full|paid in full|fully (?:paid|settled)", re.I)
PARTIAL = re.compile(r"\bonly\b.*\b(received|paid)\b|\bremains? unpaid\b|partial", re.I)
NO_DATE = re.compile(r"does not state the date|date .{0,40}not (?:stated|given)|no date", re.I)

def extract_payment_fields(pdf_path, page=1, party="unknown"):
    """Return {status, amount, date, evidence:{field:{...}}} for ONE document, from its text.
    Date = date of the PAYMENT/RECEIPT only (never invoice-issue / due / certificate date)."""
    text = native_page_text(pdf_path, page)
    out = {"party": party, "source_file": str(pdf_path), "page": page,
           "status": {"value": "not_stated"}, "amount": {"value": None},
           "date": {"value": None, "status": "missing"}}
    sents = list(sentences(text))
    def ev(s, a, b): return {"page": page, "offset_start": a, "offset_end": b, "exact_text": text[a:b],
                             "offset_representation": "native_pdf_page_text", "source_file": str(pdf_path)}
    for s, a, b in sents:
        n = norm(s)
        negated = re.search(r"\b(denies|disputes|not|no-dues)\b", n, re.I)   # "denies that the invoice was fully settled" is NOT a full-payment assertion
        if FULL.search(n) and not negated and out["status"]["value"] != "partial_payment_asserted":
            out["status"] = {"value": "full_payment_asserted", "evidence": ev(s, a, b)}
        elif re.search(r"\bonly\b", n) and re.search(r"received|paid", n) and AMT_RE.search(n):
            out["status"] = {"value": "partial_payment_asserted", "evidence": ev(s, a, b)}
            out["amount"] = {"value": parse_amount(n), "currency": "INR", "evidence": ev(s, a, b)}
    # payment amount+date: a sentence with 'paid on <date>' (respondent style) or received sentence
    for s, a, b in sents:
        n = norm(s)
        if re.search(r"\bwas paid on\b|\bpaid on\b|\breceived on\b", n) and AMT_RE.search(n):
            # evidence span may also need the previous clause only if the date wraps; sentence is enough
            out["amount"] = {"value": parse_amount(n), "currency": "INR", "evidence": ev(s, a, b)}
            d = parse_date(n)
            if d: out["date"] = {"value": d, "evidence": ev(s, a, b)}
    if out["date"]["value"] is None:
        for s, a, b in sents:
            if NO_DATE.search(norm(s)):
                out["date"] = {"value": None, "status": "missing", "evidence": ev(s, a, b)}
    return out

def compare(petition_fields, reply_fields):
    rows = []
    for f in ("status", "amount", "date"):
        p, r = petition_fields[f], reply_fields[f]
        pv, rv = p.get("value"), r.get("value")
        if pv is None or rv is None:
            c = "one_missing_one_asserted" if (pv is None) != (rv is None) else "both_missing"
        else:
            c = "agree" if pv == rv else "conflicting_assertions_no_court_finding"
        rows.append({"field": f, "petition": p, "reply": r, "comparison": c,
                     "note": "party assertions, not a court finding"})
    return rows
