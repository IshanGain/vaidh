"""Run once from C:\\vaidh:  python polish.py   (backup: app.py.bak7)"""
import re
from pathlib import Path

app = Path("app.py")
src = original = app.read_text(encoding="utf-8")
if "TECH = st.toggle" in src:
    raise SystemExit("Already applied.")


def sub(old, new):
    """Replace one exact piece of text; new may use __IND__ for that line's indent."""
    global src
    found = list(re.finditer(rf"(?m)^([ \t]*)[^\n]*?({re.escape(old)})", src))
    if len(found) != 1:
        raise SystemExit(f"Nothing changed. Expected 1 match, found {len(found)}: {old}")
    m = found[0]
    src = src[:m.start(2)] + new.replace("__IND__", m[1]) + src[m.end(2):]


# 5. Technical details behind one switch
sub('st.caption("Scope: Private client files + shared public legal library.")',
    'st.caption("Scope: Private client files + shared public legal library.")\n'
    '__IND__TECH = st.toggle("Show technical details", False)')
sub('''"Offsets": f"{e['start']}-{e['end']}"}''', '''**({"Offsets": f"{e['start']}-{e['end']}"} if TECH else {})}''')
sub('"SHA-256": x["sha256"][:12],', '**({"SHA-256": x["sha256"][:12]} if TECH else {}),')
sub('"Checkpoint": v["saved_to"],', '**({"Checkpoint": v["saved_to"]} if TECH else {}),')
sub('''f"[{i}] {sx['title'][:65]} ({sx['document_id']}, chars {sx['start']}-{sx['end']}){tag}"''',
    '''f"[{i}] {sx['title'][:65]}{tag}"''')
sub('render_highlight_box(docs[sx["document_id"]]["text"]',
    '''st.caption(f"{sx['document_id']}, characters {sx['start']}-{sx['end']}")\n'''
    '''__IND__render_highlight_box(docs[sx["document_id"]]["text"]''')
sub('''f"#{i}  {p['title'][:70]} | {p['document_id']} | chars {p['start']}-{p['end']}"''',
    '''f"#{i}  {p['title'][:70]}"''')
sub('st.write(p["text"])',
    '''st.caption(f"{p['document_id']}, characters {p['start']}-{p['end']}")\n__IND__st.write(p["text"])''')

# 2. Plain labels (stored values are unchanged, so the search logic is too)
sub('m = f0.selectbox("Retrieval method", methods, ',
    'm = f0.selectbox("Search method", methods,\n'
    '__IND__                 format_func=lambda x: {"Sparse (BM25)": "Keywords (Sparse, BM25)", "Dense": "Meaning (Dense)",\n'
    '__IND__                                        "Hybrid (RRF)": "Keywords + meaning (Hybrid)"}.get(x, x),\n'
    '__IND__                 ')
HELP = ("Recall@5: share of known relevant passages found in the top five. "
        "MRR@5: 1 divided by the position of the first relevant result.")
for title in ["Retrieval Benchmark: Sparse vs. Dense vs. Hybrid (Q01-Q10)", "GraphRAG Ablation (Q03, Q07, Q09)",
              "Public Evaluation Comparison (10 Cases)"]:
    sub(f'st.subheader("{title}")', f'st.subheader("{title}", help="{HELP}")')

compile(src, "app.py", "exec")
Path("app.py.bak7").write_text(original, encoding="utf-8")
app.write_text(src, encoding="utf-8")
print("Done. Run: streamlit run app.py")