"""Run once from C:\\vaidh:  python improve_app.py   (backup: app.py.bak4)"""
import re
from pathlib import Path

app = Path("app.py")
src = original = app.read_text(encoding="utf-8")


def sub(pattern, repl, flags=re.M):
    global src
    src, n = re.subn(pattern, repl, src, flags=flags)
    if n != 1:
        raise SystemExit(f"Nothing changed. Expected 1 match, found {n}: {pattern}")


# Header and tab names
sub(r"^# -+ Main Header\n.*?(?=^tabs = st\.tabs)", lambda m: "ui.header(CLIENT)\n\n", re.M | re.S)
for old, new in [("1. Documents", "Documents"), ("2. Search & Answer", "Search"), ("3. Reranker", "Reranker"),
                 ("4a. Compare Accounts", "Compare"), ("4b. Meeting & Minutes", "Minutes"),
                 ("5. Dependability", "Dependability")]:
    sub(rf'^        "{re.escape(old)}",$', lambda m: f'        "{new}",')

# Fold secondary sections
for title in ["Public Sample Pages (Shared Law & Synthetic Scans)", "Legal Library Record Viewer",
              "Corpus Growth & Scaling Notes"]:
    sub(rf'with st\.container\(border=True\):\n +st\.subheader\("{re.escape(title)}"\)',
        lambda m: f'with st.expander("{title}"):')

# Color-coded result tables
for key in ["Field", "Claim ID"]:
    sub(rf'st\.dataframe\((?=\n +\[\n +\{{\n +"{key}")', "ui.table(")

# Upload registration and name detection (skipped if apply_final.py already ran)
if "extras.upload_panel" not in src:
    sub(r"^    with col_up:\n.*?(?=^# =+ 2\. SEARCH)",
        lambda m: '    with col_up:\n        extras.upload_panel(Registry, ART / "registry.json", SCOPE, ART / "uploads",\n'
                  '                            native_page_text)\n\n', re.M | re.S)
    sub(r"^def extract_entities\(", lambda m: "ENTITY_PATTERNS += extras.NAME_PATTERNS\n\n\n" + m[0])
    src = src.replace("import hashlib\n", "")

compile(src, "app.py", "exec")
Path("app.py.bak4").write_text(original, encoding="utf-8")
app.write_text(src, encoding="utf-8")
print("Done. Run: streamlit run app.py")