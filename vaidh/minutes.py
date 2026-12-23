"""Task 4: structured minutes from PREDICTED roles. Rule-based; every item quotes its source span (id, turn, speaker, offsets).
Owners/deadlines are filled only when the text states them, otherwise 'not stated'. Suggestions never become actions; rejected/deferred
proposals and cancelled work are shown with their status instead of being dropped or promoted."""
from __future__ import annotations
import re
from .search import tok

DATE = re.compile(r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}(?:\s+at\s+\d{1,2}(?::\d{2})?\s*[ap]\.?m\.?)?", re.I)
NEG_DEC = re.compile(r"\b(not agreed|have not (?:agreed|approved)|no decision|hold off|do not book|not authori[sz]ed|no one is authori[sz]ed|stays? internal|not approved|keep any draft|no exhibit number|do not (?:send|book|proceed|file|release|share|issue))\b", re.I)
CANCEL = re.compile(r"\b(cancel|no longer|withdraw|drop(?:ped)?|scrap|called off)\w*", re.I)
REVISE = re.compile(r"\b(instead|revised?|replace[sd]?|changed? to|supersede)\w*", re.I)
NO_FIELD = re.compile(r"\b(not (?:been )?(?:assigned|set|agreed)|no (?:agreed )?(?:date|deadline)|unassigned|no person|no date)\b", re.I)
LOW_CONF = 0.75        # untuned, a plain choice: below this the role is flagged for a human to verify
RESTRICT = re.compile(r"\b(will not|won't|shall not|will never)\b", re.I)

def _src(s): return {"conf": s.get("conf"), "span_id": s["span_id"], "turn_id": s["turn_id"], "speaker": s["speaker"], "offset_start": s["offset_start"], "offset_end": s["offset_end"], "text": s["text"]}
def _terms(s): return set(tok(s["text"]))

def _owner(s, speakers):
    t = s["text"].strip()
    if re.search(r"(?i)\b(i will|i'll|i’ll|i can|i shall|i accept)\b", t) or re.search(r"(?i)\bput my name\b", t): return s["speaker"], "stated (first person)"
    m = re.match(r"^([A-Z][a-z]+)\b[,:]?\s+(?:please|could you|can you|would you|you)\b", t) or re.match(r"^([A-Z][a-z]+),\s", t)
    if m and m.group(1) in speakers: return m.group(1), "stated (addressed by name)"
    if re.search(r"(?i)\bsomeone\b", t): return "not stated", "text says 'someone'"
    if re.match(r"(?i)^we\b", t): return "not stated", "group commitment ('we'); no individual named"
    return "not stated", "no owner in the text"

def build_minutes(spans, speakers=None):
    """spans: ordered list of dicts with speaker, turn_id, span_id, offsets, text and `role` (the PREDICTED label)."""
    speakers = set(speakers or {s["speaker"] for s in spans}); by = {}
    for i, s in enumerate(spans): by.setdefault(s["role"], []).append(i)
    M = {k: [] for k in ("facts", "document_status", "legal_references", "legal_interpretations", "decisions", "actions", "proposals", "open_questions", "risks", "scheduled_events", "deadlines")}
    simple = {"FACT": "facts", "DOCUMENT_STATUS": "document_status", "LEGAL_REFERENCE": "legal_references", "LEGAL_INTERPRETATION": "legal_interpretations",
              "OPEN_QUESTION": "open_questions", "RISK": "risks"}
    for role, key in simple.items():
        for i in by.get(role, []): M[key].append({"source": _src(spans[i])})
    for role, key in (("SCHEDULED_EVENT", "scheduled_events"), ("DEADLINE", "deadlines")):
        for i in by.get(role, []): M[key].append({"dates_in_text": DATE.findall(spans[i]["text"]) or ["not stated"], "source": _src(spans[i])})
    # decisions: agreed vs rejected/deferred; rejected ones are linked to the proposal they resolve
    recs = [(i, _terms(spans[i])) for i in by.get("RECOMMENDATION", [])]
    decs = []
    for i in by.get("DECISION", []):
        s = spans[i]; neg = bool(NEG_DEC.search(s["text"]))
        d = {"status": "rejected_or_deferred" if neg else "agreed", "source": _src(s), "resolves_proposal": None, "supersedes": None}
        if neg:
            cand = [(len(t & _terms(s)), j) for j, t in recs if i - 8 <= j < i]          # only proposals in the preceding 8 spans
            cand = [c for c in cand if c[0] >= 2]                                         # and sharing >= 2 content terms
            if cand: d["resolves_proposal"] = spans[max(cand)[1]]["span_id"]
        for p in decs:
            if p["status"] == "agreed" and REVISE.search(s["text"]) and len(_terms(spans[i]) & _terms({"text": p["source"]["text"]})) >= 3: p["status"] = "superseded"; d["supersedes"] = p["source"]["span_id"]
        decs.append(d)
    M["decisions"] = decs
    rejected = {d["resolves_proposal"] for d in decs if d["resolves_proposal"]}
    for i, t in recs: M["proposals"].append({"status": "not adopted (see decision)" if spans[i]["span_id"] in rejected else "proposed, not agreed", "source": _src(spans[i])})
    # actions: owner and deadline only if stated; cancellation by later text
    for i in by.get("ACTION_ITEM", []):
        s = spans[i]; owner, why = _owner(s, speakers); dl, dl_src = "not stated", None
        if owner == "not stated" and re.match(r"^[A-Z][a-z]+\b", s["text"].strip()) and not re.match(r"(?i)^(we|i|someone|if|the|this)\b", s["text"].strip()):
            prev = [a for a in M["actions"] if a["source"]["turn_id"] == s["turn_id"] and a["owner"] != "not stated"]      # imperative continuing an instruction in the same turn
            if prev: owner, why = prev[-1]["owner"], "continues the instruction to the same person earlier in this turn"
        for j in range(i + 1, min(i + 3, len(spans))):
            if spans[j]["turn_id"] != s["turn_id"]: break
            if spans[j]["role"] == "DEADLINE": dl, dl_src = spans[j]["text"], _src(spans[j]); break
        m = DATE.search(s["text"]) if dl == "not stated" else None
        if m: dl = m.group(0)
        later = [spans[j] for j in range(i + 1, len(spans)) if spans[j]["role"] in ("DECISION", "ACTION_ITEM", "OTHER") and len(_terms(spans[j]) & _terms(s)) >= 3]
        status = "cancelled" if any(CANCEL.search(x["text"]) for x in later) else "active"
        if RESTRICT.search(s["text"]): status = "restriction (commitment NOT to do something)"
        if re.match(r"(?i)^i (accept|agree)", s["text"].strip()): status = "acceptance of an earlier action"
        M["actions"].append({"task": s["text"], "owner": owner, "owner_basis": why, "deadline": dl, "deadline_source": dl_src, "status": status, "source": _src(s)})
    return M

def to_markdown(M, title="Minutes"):
    L = [f"# {title}", "_Generated from predicted roles. Each line quotes its source span; 'not stated' means the transcript does not say._"]
    def src(x):
        s = x["source"]; flag = f" **VERIFY: low model confidence {s['conf']:.2f}**" if s.get("conf") is not None and s["conf"] < LOW_CONF else ""
        return f"[{s['span_id']}/{s['turn_id']} {s['speaker']}, chars {s['offset_start']}-{s['offset_end']}]{flag}"
    for key, head in (("facts", "Relevant statements (assertions, not established facts)"), ("document_status", "Documents and evidence status"),
                      ("legal_references", "Legal references"), ("legal_interpretations", "Legal views (attributed)"), ("open_questions", "Open questions"), ("risks", "Risks")):
        if M[key]: L += [f"\n## {head}"] + [f"- {x['source']['text']} {src(x)}" for x in M[key]]
    if M["decisions"]: L += ["\n## Decisions"] + [f"- **{d['status']}**: {d['source']['text']} {src(d)}" + (f" (resolves proposal {d['resolves_proposal']})" if d["resolves_proposal"] else "") for d in M["decisions"]]
    if M["actions"]: L += ["\n## Actions"] + [f"- [{a['status']}] {a['task']} - owner: **{a['owner']}**; deadline: **{a['deadline']}** {src(a)}" for a in M["actions"]]
    if M["proposals"]: L += ["\n## Proposals (never treated as actions)"] + [f"- ({p['status']}) {p['source']['text']} {src(p)}" for p in M["proposals"]]
    for key, head in (("scheduled_events", "Scheduled events"), ("deadlines", "Dates and deadlines")):
        if M[key]: L += [f"\n## {head}"] + [f"- {', '.join(x['dates_in_text'])}: {x['source']['text']} {src(x)}" for x in M[key]]
    return "\n".join(L)