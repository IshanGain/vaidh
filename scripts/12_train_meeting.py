"""Task 4: fine-tune DistilBERT to classify each supplied span into one of 12 roles, with surrounding context.
INITIAL model  = same architecture + same label mapping + same context rule, but a freshly initialised 12-label head (seed 0): untrained.
FINE-TUNED     = fine-tuned on train.jsonl; epoch (1..MAXEP) chosen by macro-F1 on dev.jsonl ONLY. public_eval is touched once, at the end.
Run: python scripts/12_train_meeting.py --root "<pack>"   (CPU: expect roughly 10-40 minutes)"""
import argparse, csv, json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaidh.meetings import *
BASE, LR, BS, SEED, MAXEP, MAXLEN = "distilbert-base-uncased", 5e-5, 16, 0, 4, 192

def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args(); Path("artifacts").mkdir(exist_ok=True)
    tr, dv, ev = (examples(load_split(a.root, s)) for s in ("train", "dev", "public_eval"))
    print(f"spans: train={len(tr)} dev={len(dv)} public_eval={len(ev)}")
    tok = AutoTokenizer.from_pretrained(BASE)
    def batches(ex, bs, shuffle=False, rng=None):
        idx = list(range(len(ex)));  rng.shuffle(idx) if shuffle else None
        for i in range(0, len(idx), bs):
            b = [ex[j] for j in idx[i:i + bs]]
            yield b, tok([x["text_a"] for x in b], [x["text_b"] for x in b], truncation="only_second", max_length=MAXLEN, padding=True, return_tensors="pt")
    def predict(model, ex):
        model.eval(); probs = []
        with torch.no_grad():
            for b, enc in batches(ex, 32): probs += torch.softmax(model(**enc).logits, -1).tolist()
        return np.array(probs)
    def new_model():
        torch.manual_seed(SEED); return AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=12, id2label=dict(enumerate(LABELS)), label2id=L2I)
    init = new_model(); log = {"config": {"base": BASE, "lr": LR, "bs": BS, "seed": SEED, "maxep": MAXEP, "maxlen": MAXLEN, "context": f"{BEFORE} before / {AFTER} after"}, "epochs": []}
    m = new_model(); opt = torch.optim.AdamW(m.parameters(), lr=LR); rng = random.Random(SEED); best = (-1, None, 0); t0 = time.time()
    for ep in range(1, MAXEP + 1):
        m.train(); tot = 0
        for b, enc in batches(tr, BS, True, rng):
            loss = torch.nn.functional.cross_entropy(m(**enc).logits, torch.tensor([x["label"] for x in b])); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        pd = predict(m, dv).argmax(1); f = macro_f1([x["label"] for x in dv], pd.tolist())
        rec = {"epoch": ep, "train_loss": tot / len(tr), "dev_macro_f1": f, "dev_micro_f1": micro_f1([x["label"] for x in dv], pd.tolist()), "seconds": round(time.time() - t0)}
        log["epochs"].append(rec); print(rec)
        if f > best[0]: best = (f, {k: v.clone() for k, v in m.state_dict().items()}, ep)      # checkpoint with best DEV macro-F1
    m.load_state_dict(best[1]); log["chosen_epoch"] = best[2]; log["dev_macro_f1_at_choice"] = best[0]
    m.save_pretrained("artifacts/meeting_model"); tok.save_pretrained("artifacts/meeting_model")
    yt = [x["label"] for x in ev]; res = {}
    for name, model in (("initial", init), ("fine_tuned", m)):
        P = predict(model, ev); yp = P.argmax(1).tolist(); res[name] = {"macro_f1": macro_f1(yt, yp), "micro_f1": micro_f1(yt, yp), "per_class": per_class(yt, yp)}
        with open(f"artifacts/meeting_predictions_{name}.jsonl", "w", encoding="utf-8") as f:
            for x, p in zip(ev, P): f.write(json.dumps({"meeting_id": x["meeting_id"], "span_id": x["span_id"], "gold": LABELS[x["label"]], "pred": LABELS[int(p.argmax())], "probs": [round(float(v), 4) for v in p]}) + "\n")
        print(f"\n{name}: macro-F1={res[name]['macro_f1']:.3f} micro-F1(accuracy)={res[name]['micro_f1']:.3f} on {len(yt)} public_eval spans")
    with open("artifacts/meeting_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["label", "support", "init_P", "init_R", "init_F1", "ft_P", "ft_R", "ft_F1"])
        for a_, b_ in zip(res["initial"]["per_class"], res["fine_tuned"]["per_class"]):
            w.writerow([a_["label"], a_["support"]] + [round(a_[k], 3) for k in ("precision", "recall", "f1")] + [round(b_[k], 3) for k in ("precision", "recall", "f1")])
    print(f"\n{'label':22s}{'n':>4s} | {'initial P/R/F1':^20s} | {'fine-tuned P/R/F1':^20s}")
    for a_, b_ in zip(res["initial"]["per_class"], res["fine_tuned"]["per_class"]):
        print(f"{a_['label']:22s}{a_['support']:4d} | {a_['precision']:.2f} {a_['recall']:.2f} {a_['f1']:.2f}      | {b_['precision']:.2f} {b_['recall']:.2f} {b_['f1']:.2f}")
    json.dump({"log": log, "results": res}, open("artifacts/meeting_training_report.json", "w"), indent=1); print("\nsaved artifacts/meeting_model, predictions, per-class CSV and report.")

if __name__ == "__main__": main()