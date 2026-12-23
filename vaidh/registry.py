"""Task 1/5: document identity. Same bytes -> alias of one record; same logical doc, new bytes -> new
version (old version stays openable); anything else -> new document. Citations store (doc_id, version, hash),
never 'latest'."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from .pdftext import native_page_text, norm

def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def content_hash(pdf, page=1) -> str:
    return hashlib.sha256(norm(native_page_text(pdf, page)).encode("utf-8")).hexdigest()

class Registry:
    def __init__(self, path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"docs": {}}
    def save(self): self.path.write_text(json.dumps(self.d, indent=1, ensure_ascii=False), encoding="utf-8")
    def add(self, file, scope, logical_id=None, version=None):
        """scope: 'public' | 'matter-a' | 'matter-b'. Returns (decision, record)."""
        fh = sha256_file(file); name = Path(file).name
        for lid, rec in self.d["docs"].items():          # identical bytes inside the SAME scope only
            if rec["scope"] != scope: continue
            for v in rec["versions"]:
                if v["sha256"] == fh:
                    if name not in v["aliases"]: v["aliases"].append(name)
                    self.save(); return "identical_duplicate_alias_added", {"doc": lid, **v}
        lid = logical_id or Path(file).stem
        rec = self.d["docs"].setdefault(lid, {"scope": scope, "versions": []})
        if rec["scope"] != scope: raise PermissionError("logical id belongs to another scope")
        vid = version or f"v{len(rec['versions']) + 1}"
        v = {"version": vid, "sha256": fh, "file": str(file), "aliases": [name], "superseded_by": None}
        if rec["versions"]: rec["versions"][-1]["superseded_by"] = vid
        rec["versions"].append(v); self.save()
        return ("corrected_copy_new_version" if len(rec["versions"]) > 1 else "new_document"), {"doc": lid, **v}
    def open_cited(self, doc, version, scope):
        rec = self.d["docs"][doc]
        if rec["scope"] != scope and rec["scope"] != "public": raise PermissionError("wrong client")
        v = next(x for x in rec["versions"] if x["version"] == version)
        newer = rec["versions"][-1]["version"] if rec["versions"][-1]["version"] != version else None
        return {"file": v["file"], "newer_copy_exists": newer}
