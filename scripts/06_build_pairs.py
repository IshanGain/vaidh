"""Task 3: build DRAFT relevance pairs from TRAIN-only records, with leakage checks.
Every row is a PROPOSAL (label_status=needs_human_check) -- you must open the full passage and confirm/fix the label.
Run: python scripts/06_build_pairs.py --root "<pack>"   -> artifacts/relevance_pairs.jsonl + artifacts/relevance_pairs_review.csv"""
import argparse, csv, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.search import tok, load_passages
from rank_bm25 import BM25Okapi

# (question_id, split, question, doc-suffix, [positive spans], [hard-negative spans: same doc, shares words, different issue])
Q = [
 ("T01","train","Does an arbitration clause covering all disputes connected with the contract still apply after the contract is terminated?","f779aac6b4d00d4a",["8443-9674"],["4989-6040"]),
 ("T02","val","Can time spent prosecuting an earlier suit in good faith be excluded when computing limitation for a fresh suit?","51146cb6f2d4a901",["2735-3898"],["1572-2734"]),
 ("T03","train","Must a plaintiff show continuous readiness and willingness to perform to obtain specific performance?","1b274f17b9d58518",["3765-4989","11985-13069"],[]),
 ("T04","train","Can a first appellate court grant a decree for specific performance when the plaintiff filed no cross-objection or appeal?","063a67367afddce7",["20165-21622"],["19687-20163"]),
 ("T05","train","Does impossibility in the takeover regulations cover legal impossibility and a natural disaster?","bb8a46fc76b55876",["31357-32249"],["27149-27699"]),
 ("T06","train","Can a party that invoked the arbitration clause dispute the arbitrator's jurisdiction because the ban order was passed under a general manual?","2a0201a6338e4e2f",["4260-5276"],["1210-2231"]),
 ("T07","val","Did the bank charge less than the contractual interest rate because of an internal head-office circular?","ad43fdf0069f307f",["2021-3195"],["950-2020"]),
 ("T08","val","Can a licence be cancelled for a default that was not the subject of the show cause notice?","1de9278f634d1c5c",["17521-18632"],["13946-15043"]),
 ("T09","train","Can a counter-claim for specific performance be treated as a cross-suit after the limitation period has run?","1efc9b85b708eafe",["58164-59316"],["17913-19003"]),
 ("T10","train","Is an advance repaid by an employee a loan transaction whose breach consequences are set by the rules?","2b81e6d39b3451b3",["13721-14880"],["56034-57147"]),
 ("T11","val","What maximum penalty can the Commissioner impose on a dealer who did not include the purchase price in turnover?","74f1b1c23655d62b",["23271-24193"],["28856-29631"]),
]
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args(); R = Path(a.root) / "data"
P = load_passages("artifacts/passages.jsonl"); byid = {p["passage_id"]: p for p in P}
split = {}; fam = {}
for l in open(R / "clean_corpus/splits.jsonl", encoding="utf-8"):
    s = json.loads(l); split[s["document_id"]] = s["split"]; fam[s["document_id"]] = s["case_family_id"]
refs = [json.loads(l) for l in open(R / "evaluation/retrieval_reference_passages.jsonl", encoding="utf-8")]
ref_docs = {p["document_id"] for r in refs for p in r["relevant_passages"]}
ref_txt = [re.sub(r"\s+", " ", p["exact_text"]) for r in refs for p in r["relevant_passages"]]
def quotes_reference(text):                      # leakage check: does this passage contain public reference text?
    t = re.sub(r"\s+", " ", text)
    return any(len(n) >= 60 and (n[:80] in t or n[-80:] in t) for n in ref_txt)
def usable(p): return split[p["document_id"]] == "train" and p["document_id"] not in ref_docs and not quotes_reference(p["text"])
VAL_SUF = {suf for _, qs, _, suf, _, _ in Q if qs == "val"}                       # whole validation cases are held out
is_val_doc = lambda d: any(d.endswith(x) for x in VAL_SUF)
pools = {"train": [p for p in P if usable(p) and not is_val_doc(p["document_id"])],   # train negatives NEVER come from validation cases
         "val":   [p for p in P if usable(p) and is_val_doc(p["document_id"])]}       # validation negatives ONLY from validation cases
bms = {k: BM25Okapi([tok(p["text"]) for p in v]) for k, v in pools.items()}; rng = random.Random(0)
rows = []
def add(qid, qsplit, q, p, label, kind, reason):
    assert usable(p), f"LEAKAGE: {p['passage_id']}"                 # hard stop if anything non-train / public slips in
    rows.append({"question_id": qid, "set": qsplit, "question": q, "document_id": p["document_id"], "case_family_id": fam[p["document_id"]],
                 "passage_id": p["passage_id"], "offset_start": p["start"], "offset_end": p["end"], "passage": p["text"],
                 "label": label, "kind": kind, "reason": reason, "label_status": "needs_human_check"})
for qid, qs, q, suf, pos, neg in Q:
    did = next(d for d in {p["document_id"] for p in P} if d.endswith(suf))
    for s in pos: add(qid, qs, q, byid[f"{did}:{s}"], 1, "positive", "PROPOSED: addresses the question directly -- verify")
    for s in neg: add(qid, qs, q, byid[f"{did}:{s}"], 0, "hard_negative_same_doc", "PROPOSED: same case, shares words, different issue -- verify")
    used = {r["passage_id"] for r in rows if r["question_id"] == qid}
    pool = pools[qs]; sc = bms[qs].get_scores(tok(q)); added = 0     # BM25 hard negatives from OTHER cases of the SAME set
    for i in sorted(range(len(pool)), key=lambda i: -sc[i]):
        p = pool[i]
        if p["document_id"] == did or p["passage_id"] in used: continue
        add(qid, qs, q, p, 0, "hard_negative_bm25_other_case", "PROPOSED: lexical match from another case -- MAY ACTUALLY BE RELEVANT, verify"); added += 1
        if added == 3: break
    for p in rng.sample([p for p in pool if p["document_id"] != did], 2):
        add(qid, qs, q, p, 0, "easy_negative_random", "PROPOSED: unrelated random passage -- verify")
with open("artifacts/relevance_pairs.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("artifacts/relevance_pairs_review.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "question_id", "set", "label", "kind", "question", "passage_id", "passage_text", "reason"])
    for n, r in enumerate(rows, 1): w.writerow([n, r["question_id"], r["set"], r["label"], r["kind"], r["question"], r["passage_id"], r["passage"], r["reason"]])
tr_docs = {r["document_id"] for r in rows if r["set"] == "train"}; va_docs = {r["document_id"] for r in rows if r["set"] == "val"}
assert not (tr_docs & va_docs), "train/validation share a case"
assert len({(r["question_id"], r["passage_id"]) for r in rows}) == len(rows), "duplicate pair"
qn = {r["question_id"] for r in rows}
print(f"rows={len(rows)} questions={len(qn)} families={len({r['case_family_id'] for r in rows if r['label']==1})} "
      f"positives={sum(r['label'] for r in rows)} val_questions={len({r['question_id'] for r in rows if r['set']=='val'})} "
      f"val_families={len({r['case_family_id'] for r in rows if r['set']=='val'})} train_leak_checks=passed")