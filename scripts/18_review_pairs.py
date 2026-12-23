"""Human review of the draft relevance pairs, one at a time. Edits artifacts/relevance_pairs_review.csv in place (backup: .orig.csv).
Keys at each prompt:  Enter = keep the proposed label | 1 = relevant | 0 = irrelevant | d = delete this row | b = back to previous | q = save and quit.
Progress is saved after every answer; run again to resume. Optional filter: --kinds positive,hard_negative_same_doc,hard_negative_bm25_other_case,easy_negative_random"""
import argparse, csv, json, shutil, textwrap
from pathlib import Path
CSV = Path("artifacts/relevance_pairs_review.csv"); PROG = Path("artifacts/review_progress.json"); ORIG = Path("artifacts/relevance_pairs_review.orig.csv")
ap = argparse.ArgumentParser(); ap.add_argument("--kinds", default="positive,hard_negative_same_doc,hard_negative_bm25_other_case,easy_negative_random"); a = ap.parse_args()
kinds = set(a.kinds.split(","))
if not ORIG.exists(): shutil.copy(CSV, ORIG)
rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig", newline=""))); fields = list(rows[0].keys())
prog = json.load(open(PROG)) if PROG.exists() else {}
def save():
    for n, r in enumerate(rows, 1): r["row"] = str(n)
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    json.dump(prog, open(PROG, "w"))
key = lambda r: f"{r['question_id']}|{r['passage_id']}"
todo = [r for r in rows if r["kind"] in kinds and key(r) not in prog]
print(f"{len(rows)} rows total, {len(todo)} still to review (kinds: {', '.join(sorted(kinds))}).")
print("Relevant (1) = the passage directly helps answer the question, even if it hurts our side. Irrelevant (0) = shares words/topic but answers a different issue, or is unrelated.\n")
i = 0
while i < len(todo):
    r = todo[i]; print("=" * 100); print(f"[{i+1}/{len(todo)}]  {r['question_id']} ({r['set']})   kind: {r['kind']}   source: {r['passage_id']}")
    print("QUESTION:", r["question"]); print("-" * 100); print(textwrap.fill(r["passage_text"], 100)); print("-" * 100)
    print(f"PROPOSED LABEL: {r['label']}   ({r['reason'][:90]})")
    while True:
        ans = input("keep=Enter | 1 | 0 | d(delete) | b(back) | q(quit) > ").strip().lower()
        if ans in ("", "1", "0", "d", "b", "q"): break
    if ans == "q": save(); print("Saved. Run again to resume."); break
    if ans == "b":
        if i > 0: i -= 1; prog.pop(key(todo[i]), None)
        continue
    if ans == "d": rows.remove(r); prog[key(r)] = "deleted"
    else:
        if ans in ("0", "1") and ans != r["label"]:
            note = input("   why did you change it? (short note) > ").strip(); r["label"] = ans; r["reason"] = f"HUMAN-CHANGED to {ans}: {note}"
        else: r["reason"] = "HUMAN-CHECKED: " + r["reason"].replace("PROPOSED: ", "")
        prog[key(r)] = "ok"
    save(); i += 1
by = {}
for r in rows: by.setdefault(r["question_id"], []).append(int(r["label"]))
print("\n=== SUMMARY ===", f"rows={len(rows)} questions={len(by)} positives={sum(map(sum, by.values()))}")
for q, ls in sorted(by.items()):
    flag = "" if (1 in ls and 0 in ls) else "   <-- needs at least one 1 AND one 0 (fix or add a row)"
    print(f"  {q}: {len(ls)} rows, {sum(ls)} relevant{flag}")
print(f"reviewed so far: {sum(1 for v in prog.values() if v == 'ok')} kept/changed, {sum(1 for v in prog.values() if v == 'deleted')} deleted. Original draft kept at {ORIG}.")