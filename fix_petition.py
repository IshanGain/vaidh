"""Run once from C:\\vaidh:  python fix_petition.py   (backup: app.py.bak6)"""
import re
from pathlib import Path

app = Path("app.py")
original = app.read_text(encoding="utf-8")

NEW = '''def use_petition():
    try:
        st.session_state["q"] = petition_question(
            native_page_text(ROOT / "data/matters/matter-a/petition.pdf", 1)
        )
    except RuntimeError as ex:
        st.error(f"Could not read petition: {ex}")

if CLIENT == "A":
    c2.button("Use Client A's Petition", use_container_width=True, on_click=use_petition)
'''

pattern = r'^( +)if CLIENT == "A" and c2\.button\(.*?st\.error\(f"Could not read petition: \{ex\}"\)\n'
src, n = re.subn(pattern, lambda m: "".join(m[1] + line if line.strip() else line
                                            for line in NEW.splitlines(True)), original, flags=re.M | re.S)
if n != 1:
    raise SystemExit(f"Nothing changed. Expected 1 match, found {n}.")
compile(src, "app.py", "exec")
Path("app.py.bak6").write_text(original, encoding="utf-8")
app.write_text(src, encoding="utf-8")
print("Fixed.")