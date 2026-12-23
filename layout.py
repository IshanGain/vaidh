"""python layout.py          rearrange sections
python layout.py --undo   restore app.py as it was"""
import re
import shutil
import sys
from pathlib import Path

app, backup = Path("app.py"), Path("app.py.before_layout")

if "--undo" in sys.argv:
    if not backup.exists():
        raise SystemExit("No backup found.")
    shutil.move(backup, app)
    raise SystemExit("Restored.")
if backup.exists():
    raise SystemExit("Already applied. Use --undo first.")

original = src = app.read_text(encoding="utf-8")


def position(pattern):
    found = list(re.finditer(pattern, src, re.M))
    if len(found) != 1:
        raise SystemExit(f"Nothing changed. Expected 1 match, found {len(found)}: {pattern}")
    return found[0].start()


def swap(first, second, end):
    global src
    a, b, c = position(first), position(second), position(end)
    if not a < b < c:
        raise SystemExit("Nothing changed. Sections are not in the expected order.")
    src = src[:a] + src[b:c] + src[a:b] + src[c:]


# Documents: upload and library move up, next to inspection
swap(r"^    col_reg, col_ocr = ", r"^    col_lib, col_up = ", r"^# =+ 2\. SEARCH")
# Search: question and results first, index counts after
swap(r"^        s1, s2, s3 = st\.columns",
     r'^        with st\.container\(border=True\):\n            st\.subheader\("Legal Library Search"\)',
     r"^    st\.divider\(\)\n    se = read_json")
# Reranker: comparison chart before training logs
swap(r"^    if rep:\n        with st\.container", r"^    if ev:\n        names = ", r"^    pairs = ART")

compile(src, "app.py", "exec")
backup.write_text(original, encoding="utf-8")
app.write_text(src, encoding="utf-8")
print("Done. To revert: python layout.py --undo")