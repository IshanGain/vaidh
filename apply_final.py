"""Run once from C:\\vaidh:  python apply_final.py   (backup: app.py.bak3)"""
import re
from pathlib import Path

app = Path("app.py")
src = original = app.read_text(encoding="utf-8")


def sub(pattern, repl, flags=0):
    global src
    src, n = re.subn(pattern, repl, src, flags=flags)
    if n != 1:
        raise SystemExit(f"Nothing changed. Expected 1 match, found {n}: {pattern}")


sub(r"^def extract_entities\(", lambda m: "ENTITY_PATTERNS += extras.NAME_PATTERNS\n\n\n" + m[0], re.M)
sub(r"^    with col_up:\n.*?(?=^# =+ 2\. SEARCH)",
    lambda m: '    with col_up:\n        extras.upload_panel(Registry, ART / "registry.json", SCOPE, ART / "uploads",\n'
              '                            native_page_text)\n\n', re.M | re.S)

compile(src, "app.py", "exec")
Path("app.py.bak3").write_text(original, encoding="utf-8")
app.write_text(src, encoding="utf-8")
print("Done.")