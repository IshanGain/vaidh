"""Task 3: fine-tune a cross-encoder reranker on YOUR VERIFIED pairs (artifacts/relevance_pairs_review.csv, saved as CSV UTF-8).
Two configurations differ in ONE data choice (the ablation):
  A = all negatives (easy + hard)      B = hard negatives removed (rows that are hard negatives AND labelled 0; a hard-negative row that review turned into a positive is kept)
Everything else is fixed: base model, lr, batch size, seed, max epochs, loss (pointwise BCE).
Selection: for each config, the epoch (1..5) with the best MEAN MRR@5 over the held-out validation questions. Classification accuracy is NOT used.
Then both configs are retrained on ALL checked pairs for their chosen epoch count, saved, and frozen. Public Q01-Q10 are never touched here.
Run: python scripts/07_train_reranker.py --root "<pack>" """
import argparse, csv, json, random, sys, time
from pathlib import Path
import numpy as np
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"; LR, BS, SEED, MAXEP, MAXLEN = 2e-5, 8, 0, 5, 320

def load_pairs(csv_path, root):
    rows = []
    for r in csv.DictReader(open(csv_path, encoding="utf-8-sig", newline="")):
        if str(r["label"]).strip() not in ("0", "1"): raise SystemExit(f"row {r.get('row')}: label must be 0 or 1, got {r['label']!r}")
        rows.append({"qid": r["question_id"], "set": r["set"].strip(), "q": r["question"], "p": r["passage_text"], "label": int(r["label"]),
                     "kind": r["kind"], "doc": r["passage_id"].split(":")[0]})
    fam = {}
    for l in open(Path(root) / "data/clean_corpus/splits.jsonl", encoding="utf-8"):
        s = json.loads(l); fam[s["document_id"]] = (s["case_family_id"], s["split"])
    ref_docs = {p["document_id"] for l in open(Path(root) / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8")
                for p in json.loads(l)["relevant_passages"]}
    for r in rows:
        assert fam[r["doc"]][1] == "train", f"{r['doc']} is not a train record"
        assert r["doc"] not in ref_docs, f"{r['doc']} is a public reference document"
        r["fam"] = fam[r["doc"]][0]
    by = {}
    for r in rows: by.setdefault(r["qid"], []).append(r)
    for q, rs in by.items():
        assert any(x["label"] == 1 for x in rs) and any(x["label"] == 0 for x in rs), f"{q} needs at least one 1 and one 0"
    nq = len(by); vq = {q for q, rs in by.items() if rs[0]["set"] == "val"}
    vfam = {r["fam"] for r in rows if r["set"] == "val"}; tfam = {r["fam"] for r in rows if r["set"] == "train"}
    assert len(rows) >= 60 and nq >= 10 and len(tfam | vfam) >= 5, f"need >=60 rows, >=10 questions, >=5 families (have {len(rows)}, {nq}, {len(tfam|vfam)})"
    assert len(vq) >= 3 and len(vfam) >= 2, "validation needs >=3 questions from >=2 families"
    assert not (tfam & vfam), "a family appears in both train and validation"
    return rows

def mrr_at5(order_labels):                      # labels of candidates sorted by model score (best first)
    for i, l in enumerate(order_labels[:5], 1):
        if l == 1: return 1 / i
    return 0.0

def val_mrr(score_fn, val_rows):
    by = {}
    for r in val_rows: by.setdefault(r["qid"], []).append(r)
    out = {}
    for q, rs in by.items():
        s = score_fn([(r["q"], r["p"]) for r in rs]); order = np.argsort(-np.asarray(s), kind="stable")
        out[q] = mrr_at5([rs[i]["label"] for i in order])
    return float(np.mean(list(out.values()))), out

def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--csv", default="artifacts/relevance_pairs_review.csv"); a = ap.parse_args()
    rows = load_pairs(a.csv, a.root); tr = [r for r in rows if r["set"] == "train"]; va = [r for r in rows if r["set"] == "val"]
    print(f"pairs={len(rows)} questions={len({r['qid'] for r in rows})} train_rows={len(tr)} val_rows={len(va)} val_questions={len({r['qid'] for r in va})}")
    tok = AutoTokenizer.from_pretrained(BASE)
    def scorer(model):
        model.eval()
        def f(pairs):
            out = []
            with torch.no_grad():
                for i in range(0, len(pairs), 16):
                    b = pairs[i:i + 16]; enc = tok([x[0] for x in b], [x[1] for x in b], truncation="only_second", max_length=MAXLEN, padding=True, return_tensors="pt")
                    out += model(**enc).logits.squeeze(-1).tolist()
            return out
        return f
    def fit(train_rows, epochs, on_epoch=None):
        torch.manual_seed(SEED); rng = random.Random(SEED)
        m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1); opt = torch.optim.AdamW(m.parameters(), lr=LR)
        npos = sum(r["label"] for r in train_rows); pw = torch.tensor(min(5.0, (len(train_rows) - npos) / max(npos, 1)))
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw); log = []
        for ep in range(1, epochs + 1):
            m.train(); rng.shuffle(train_rows); tot = 0
            for i in range(0, len(train_rows), BS):
                b = train_rows[i:i + BS]; enc = tok([x["q"] for x in b], [x["p"] for x in b], truncation="only_second", max_length=MAXLEN, padding=True, return_tensors="pt")
                loss = lossf(m(**enc).logits.squeeze(-1), torch.tensor([float(x["label"]) for x in b])); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
            rec = {"epoch": ep, "train_loss": tot / len(train_rows)}
            if on_epoch: rec["val_mrr5"] = on_epoch(m)
            log.append(rec); print(rec)
        return m, log
    cfgs = {"A_all_negatives": lambda rs: [dict(r) for r in rs], "B_easy_negatives_only": lambda rs: [dict(r) for r in rs if not (r["kind"].startswith("hard_negative") and r["label"] == 0)]}
    base = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1); z, _ = val_mrr(scorer(base), va)
    print(f"zero-shot pretrained cross-encoder: val MRR@5 = {z:.3f}"); report = {"zero_shot_val_mrr5": z, "configs": {}}
    Path("artifacts").mkdir(exist_ok=True)
    for name, sel in cfgs.items():
        print(f"\n== {name} (selection on validation) =="); t0 = time.time()
        _, log = fit(sel(tr), MAXEP, on_epoch=lambda m: val_mrr(scorer(m), va)[0])
        best = max(log, key=lambda r: (r["val_mrr5"], -r["epoch"]))               # best validation MRR@5; ties -> fewer epochs
        print(f"chosen epochs for {name}: {best['epoch']} (val MRR@5={best['val_mrr5']:.3f})")
        final, flog = fit(sel(tr + va), best["epoch"])                            # retrain on ALL checked pairs, then freeze
        out = Path("artifacts") / f"reranker_{name[0]}"; final.save_pretrained(out); tok.save_pretrained(out)
        report["configs"][name] = {"selection_log": log, "chosen_epochs": best["epoch"], "val_mrr5_at_choice": best["val_mrr5"],
                                    "final_train_rows": len(sel(tr + va)), "final_log": flog, "saved_to": str(out), "seconds": round(time.time() - t0)}
    json.dump(report, open("artifacts/reranker_training_report.json", "w"), indent=1)
    print("\nsaved artifacts/reranker_A, reranker_B and reranker_training_report.json. Public Q01-Q10 not used. Next: scripts/08_eval_rerank.py")

if __name__ == "__main__": main()