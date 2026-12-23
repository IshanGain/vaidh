"""Task 1: OCR the two synthetic scans and score character error rate (CER) against data/references/ocr_ground_truth.jsonl.
Run: python scripts/02_ocr_cer.py --root "<pack>"  . Normalisation (applied to BOTH sides, originals kept): NFKC + collapse whitespace."""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TESSDATA_PREFIX", str(Path(__file__).resolve().parents[1] / "tessdata"))
from vaidh.pdftext import ocr_page_text, norm

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args(); root = Path(a.root)
rows = [json.loads(l) for l in open(root / "data/references/ocr_ground_truth.jsonl", encoding="utf-8")]
print("reference keys:", list(rows[0].keys()))
def get(r, *names):
    for n in names:
        if n in r: return r[n]
    raise KeyError(f"none of {names} in {list(r)}")
out = []
for r in rows:
    ref = get(r, "text", "reference_text", "ground_truth", "transcription", "expected_text")
    src = str(get(r, "source_file", "file", "path", "pdf"))
    lang = "hin" if ("hi" in Path(src).stem.split("_")[-2:] or str(r.get("language", "")).startswith("hi")) else "eng"
    pdf = root / src if (root / src).exists() else root / "data/raw_pdfs" / Path(src).name
    hyp = ocr_page_text(pdf, int(r.get("page", 1)), lang)
    R, H = norm(ref), norm(hyp); e = lev(H, R)
    out.append({"file": Path(src).name, "lang": lang, "ref_chars": len(R), "edits": e, "CER": e / len(R), "ocr_text": hyp})
    print(f"{Path(src).name}: lang={lang} ref_chars={len(R)} edits={e} CER={e/len(R):.3%}")
    for key in ("INR", "not", "\u0928\u0939\u0940\u0902"):          # critical tokens must survive
        if key in R: print(f"   token {key!r}: ref x{R.count(key)}  ocr x{H.count(key)}")
json.dump(out, open("artifacts/ocr_cer.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
