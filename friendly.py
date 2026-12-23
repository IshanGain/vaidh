"""Run once from C:\\vaidh:  python friendly.py   (backup: app.py.bak5)"""
import re
from pathlib import Path

app = Path("app.py")
src = original = app.read_text(encoding="utf-8")
if "EXAMPLES = [" in src:
    raise SystemExit("Already applied.")


def sub(pattern, repl, flags=re.M):
    global src
    src, n = re.subn(pattern, repl, src, flags=flags)
    if n != 1:
        raise SystemExit(f"Nothing changed. Expected 1 match, found {n}: {pattern}")


# 1. One line of guidance per tab
HINTS = [
    "Pick a document, then choose a detected detail to see its source.",
    "Type a question or pick an example, then run the search. Open any result to check its source.",
    "Compare search order before and after the trained rerankers.",
    "Compare the petition with the reply, and open the sentence behind each value.",
    "Client A meeting minutes, predicted roles and model scores.",
    "Check client separation, failure handling and speed.",
]
for i, hint in enumerate(HINTS):
    sub(rf"^with tabs\[{i}\]:\n", lambda m: f'{m[0]}    st.caption("{hint}")\n')

# 4. Spinners (the search block is indented one level under the spinner)
sub(r"^            try:\n                base = .*?(?=^    st\.divider\(\)\n    se = )",
    lambda m: '            with st.spinner("Searching the legal library..."):\n'
              + re.sub(r"(?m)^(?=.*\S)", "    ", m[0]), re.M | re.S)
for name, message in [("load_corpus_passages", "Loading passages..."),
                      ("load_search_index", "Loading search index..."),
                      ("load_reranker", "Loading reranker...")]:
    sub(rf"^@st\.cache_resource\ndef {name}\(",
        lambda m: f'@st.cache_resource(show_spinner="{message}")\ndef {name}(')

# 3. Example questions
sub(r'^            c1, c2 = st\.columns\(\[3\.5, 1\], vertical_alignment="bottom"\)\n',
    lambda m: '''            EXAMPLES = [
                "Can a contractor claim unpaid money after signing a no-dues certificate?",
                "When can a party recover compensation for breach of contract?",
                "Does a written acknowledgment of debt extend the limitation period?",
            ]
            st.caption("Examples")
            for col, example in zip(st.columns(3), EXAMPLES):
                col.button(example, on_click=st.session_state.update, args=({"q": example},),
                           use_container_width=True)
''' + m[0])

compile(src, "app.py", "exec")
Path("app.py.bak5").write_text(original, encoding="utf-8")
app.write_text(src, encoding="utf-8")
print("Done. Run: streamlit run app.py")