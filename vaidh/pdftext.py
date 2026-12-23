"""Task 1: native PDF text extraction with page-level offsets.

Offsets in the supplied references are 'native_pdf_page_text' = the string that
`pdftotext` (poppler, default layout) returns for one physical page (1-based).
We extract with that same engine so (offset_start, offset_end) line up, and fall
back to OCR when a page has no usable text layer.
"""
from __future__ import annotations
import os, subprocess, shutil, re, unicodedata
from functools import lru_cache
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[1]          # C:\vaidh


@lru_cache(maxsize=None)
def find_exe(name: str) -> str | None:
    """PATH first; on Windows also search the WinGet install folders, so it works in any terminal."""
    p = shutil.which(name)
    if p:
        return p
    roots = [Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
             Path(r"C:\Program Files\Tesseract-OCR"), Path(r"C:\poppler")]
    for root in roots:
        if root.exists():
            for hit in root.rglob(f"{name}.exe"):
                return str(hit)
    return None


def native_page_text(pdf: str | Path, page: int) -> str:
    """Selectable text of ONE physical page (1-based). Raises RuntimeError on failure."""
    exe = find_exe("pdftotext")
    if exe is None:
        raise RuntimeError("step=native_extract: pdftotext (Poppler) not found")
    r = subprocess.run([exe, "-enc", "UTF-8", "-f", str(page), "-l", str(page), str(pdf), "-"],
                       capture_output=True)            # raw bytes: avoids Windows cp1252 decoding
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").strip()[:200]
        raise RuntimeError(f"step=native_extract: {Path(pdf).name} p{page}: {err}")
    text = r.stdout.decode("utf-8", "replace")
    return text.replace("\r\n", "\n").replace("\x0c", "")   # offsets in the references use \n only


def ocr_page_text(pdf: str | Path, page: int, lang: str = "eng", dpi: int = 300) -> str:
    """OCR fallback: rasterise one page with pdftoppm, read with Tesseract.
    lang: 'eng', 'hin' or 'eng+hin' (needs C:\\vaidh\\tessdata\\hin.traineddata)."""
    import tempfile, pytesseract
    from PIL import Image
    tess = find_exe("tesseract")
    ppm = find_exe("pdftoppm")
    if tess is None:
        raise RuntimeError("step=ocr: tesseract not found")
    if ppm is None:
        raise RuntimeError("step=rasterise: pdftoppm (Poppler) not found")
    pytesseract.pytesseract.tesseract_cmd = tess
    os.environ.setdefault("TESSDATA_PREFIX", str(_PROJECT / "tessdata"))
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([ppm, "-r", str(dpi), "-f", str(page), "-l", str(page), "-png", str(pdf), f"{d}/p"],
                           capture_output=True)                    # raw bytes, same Windows-safe handling
        imgs = sorted(Path(d).glob("p*.png"))
        if r.returncode != 0 or not imgs:
            err = r.stderr.decode("utf-8", "replace").strip()[:200]
            raise RuntimeError(f"step=rasterise: {Path(pdf).name} p{page}: {err}")
        try:
            return pytesseract.image_to_string(Image.open(imgs[0]), lang=lang)
        except Exception as e:
            raise RuntimeError(f"step=ocr: {Path(pdf).name} p{page} lang={lang}: {str(e)[:200]}")


def looks_corrupt(text: str) -> bool:
    """Cheap check used to decide native -> OCR switching."""
    t = text.strip()
    if len(t) < 20:
        return True
    bad = sum(1 for c in t if c == "\ufffd" or (unicodedata.category(c) == "Co"))
    return bad / len(t) > 0.02


def extract_page(pdf, page, lang="eng", force_ocr=False):
    """Returns dict(text, method, note). Native first; OCR if empty/corrupt."""
    if not force_ocr:
        try:
            t = native_page_text(pdf, page)
            if not looks_corrupt(t):
                return {"text": t, "method": "native", "note": ""}
            note = "native text empty/corrupt -> OCR"
        except RuntimeError as e:
            note = f"native failed ({e}) -> OCR"
    else:
        note = "OCR forced"
    return {"text": ocr_page_text(pdf, page, lang), "method": "ocr", "note": note}


# --- normalisation used ONLY for comparisons (originals are always kept) ---
_LIG = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl"}
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for k, v in _LIG.items():
        s = s.replace(k, v)
    return re.sub(r"\s+", " ", s).strip()
