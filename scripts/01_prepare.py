"""Day 1: chunk the corpus + register client files. Run from C:\\vaidh:  python scripts/01_prepare.py --root "<pack>"."""
import argparse, json, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.chunking import build_passages
from vaidh.registry import Registry

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
root = Path(a.root); out = Path("artifacts"); out.mkdir(exist_ok=True)
stats = build_passages(root / "data/clean_corpus/documents.jsonl", out / "passages.jsonl")
print("corpus:", stats)
reg = Registry(out / "registry.json")
for f, scope, lid, ver in [("petition.pdf", "matter-a", "matter-a-petition", "v1"),
                           ("response_v1.pdf", "matter-a", "matter-a-response", "v1"),
                           ("response_v2.pdf", "matter-a", "matter-a-response", "v2"),
                           ("private_note.pdf", "matter-b", "matter-b-note", "v1"),
                           ("response.pdf", "matter-b", "matter-b-response", "v1")]:
    print(f, reg.add(root / "data/matters" / scope / f, scope, lid, ver)[0])
# duplicate check on the Hindi statute alias (bytes compared, not re-extracted)
hi = root / "data/raw_pdfs"
if (hi / "statute_contract_source_hi_duplicate.pdf").exists():
    reg.add(hi / "statute_contract_source_hi.pdf", "public", "statute-contract-hi", "v1")
    print("hindi duplicate ->", reg.add(hi / "statute_contract_source_hi_duplicate.pdf", "public")[0])
print("old citation:", reg.open_cited("matter-a-response", "v1", "matter-a"))
