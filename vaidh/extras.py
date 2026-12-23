"""Openable old citation and client-scoped invoice answer."""
import hashlib
import html
import re
from pathlib import Path

import streamlit as st

STOP = {"the", "a", "an", "of", "on", "in", "is", "was", "what", "and", "to", "for", "this", "does", "about", "how", "much"}


def _show(text, start, end):
    body = (html.escape(text[max(0, start - 250):start]) + "<mark>" + html.escape(text[start:end])
            + "</mark>" + html.escape(text[end:end + 250]))
    st.markdown(f"<div class='evidence-box'>{body.replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)


def old_citation(registry, scope, root, extract_fields, read_page):
    o = registry.open_cited("matter-a-response", "v1", scope)
    path = Path(o["file"])
    if not path.exists():
        path = Path(root) / path
    if st.toggle("Open the old citation (original reply, v1)", key="old_cite"):
        if o["newer_copy_exists"]:
            st.warning("You are reading the original reply. A newer corrected copy exists.")
        ev = extract_fields(path, 1, "reply v1")["date"].get("evidence")
        if not ev:
            st.info("No payment date sentence could be located in the original reply.")
            return
        st.caption(f"{path.name}, page {ev['page']}, characters {ev['offset_start']}-{ev['offset_end']}")
        _show(read_page(ev["source_file"], ev["page"]), ev["offset_start"], ev["offset_end"])


def find_sentences(question, files, read_page, top=3):
    """Searches only the files passed in, so another client's text is never read."""
    words = lambda s: set(re.findall(r"[a-z0-9]+", s.lower())) - STOP
    q, hits = words(question), []
    for f in files:
        text = read_page(f, 1)
        for m in re.finditer(r"\S.*?(?:[.?!](?=\s)|\n\s*\n|$)", text, re.S):
            score = len(q & words(m[0]))
            if score:
                hits.append((score, "INR" in m[0], f, text, m.start(), m.end()))
    return sorted(hits, key=lambda h: (h[1] and "paid" in h[3][h[4]:h[5]].lower(), h[0]), reverse=True)[:top]


def client_answer(client, files, read_page):
    with st.container(border=True):
        st.subheader(f"Invoice question, Client {client} files only")
        q = st.text_input("Question", "What amount was paid on the invoice?", key=f"inv_q_{client}")
        try:
            hits = find_sentences(q, files, read_page)
        except RuntimeError as ex:
            st.error(f"Could not read a client file. Diagnostic: {ex}")
            return
        if not hits:
            st.warning("The supplied client files cannot answer this question.")
        for _, _, f, text, start, end in hits:
            with st.expander(" ".join(text[start:end].split())):
                st.caption(f"{f.name}, page 1, characters {start}-{end}")
                _show(text, start, end)
        st.caption("Files searched: " + (", ".join(f.name for f in files) or "none"))
        if client != "A":
            leaked = any("A-CEDAR-741" in h[3] for h in hits)
            (st.error if leaked else st.success)(
                "A-CEDAR-741 found in this answer's sources." if leaked else "A-CEDAR-741 is not in this answer's sources.")


# ---- Names and organisations (rule-based)
_W = r"[A-Z][A-Za-z&'\-]*"
NAME_PATTERNS = [
    ("person", rf"\b(?:Mr|Ms|Mrs|Shri|Smt|Dr|Justice|Advocate)\.?[ \t]+(?:[A-Z]\.[ \t]*)*{_W}(?:[ \t]+{_W}){{0,2}}"),
    ("organisation", rf"\b(?!(?:The|This|A|An)\b){_W}(?:[ \t]+{_W}){{0,4}}?[ \t]+(?:(?:Private|Pvt\.?)[ \t]+)?"
                     r"(?:Limited|Ltd\b\.?|LLP|Corporation|Company|Bank|Authority|Enterprises|Industries|"
                     r"Constructions|Services|Traders|Court)\b"),
]


# ---- Upload registration
def register(reg, name, data, scope, store, read_page, new_version_of=None):
    """Save an upload and record it. Unreadable files are rejected before anything is recorded."""
    name, sha = Path(name).name, hashlib.sha256(data).hexdigest()
    path = Path(store) / scope / sha[:12] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    try:
        read_page(path, 1)
    except RuntimeError:
        path.unlink()
        raise
    for doc, rec in reg.d["docs"].items():
        if rec["scope"] in ("public", scope) and any(v["sha256"] == sha for v in rec["versions"]):
            return (*reg.add(path, rec["scope"]), path)
    # A matching filename alone never makes a new version; the user has to choose the document.
    logical_id = new_version_of or f"{scope}-{path.stem}-{sha[:8]}"
    return (*reg.add(path, scope, logical_id=logical_id), path)


def upload_panel(registry_cls, registry_path, scope, store, read_page):
    with st.container(border=True):
        st.subheader("Upload a document")
        if not Path(registry_path).exists():
            st.info("Registry not found. Run scripts/01_prepare.py first.")
            return
        reg = registry_cls(registry_path)
        up = st.file_uploader("PDF", type=["pdf"], key=f"up_{scope}")
        own = [k for k, v in reg.d["docs"].items() if v["scope"] == scope]
        target = st.selectbox("This file is", [None] + own, key=f"target_{scope}",
                              format_func=lambda k: f"A corrected copy of {k}" if k else "A new or duplicate document")
        if up is None or not st.button("Register file", key=f"reg_{scope}"):
            return
        try:
            decision, rec, path = register(reg, up.name, up.getvalue(), scope, store, read_page, target)
            st.success(f"{decision.replace('_', ' ')}: {rec['doc']} ({rec['version']}). "
                       f"Known as: {', '.join(rec['aliases'])}")
            st.text_area("Extracted text, page 1", read_page(path, 1), height=200)
        except RuntimeError as ex:
            st.error(f"Upload failed at step text extraction; nothing was registered. {ex}")