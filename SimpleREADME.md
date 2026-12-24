# Vaidh

A local legal document and evidence app for the Applied AI Developer Assignment, Exploration Lab, IIT Kanpur. It covers text extraction and OCR, sparse/dense/hybrid and graph-assisted search, a trained passage reranker, payment comparison, claim checking, a trained meeting-role model with minutes, and client separation. The technical report is in `report.pdf`.

## Requirements

- **Hardware:** CPU only; no GPU. Measured on an Intel Core 5 210H with 16 GB RAM.
- **OS:** Windows 10/11, PowerShell.
- **Software:** Python 3.12, Poppler (`pdftotext`, `pdftoppm`), Tesseract OCR. English and Hindi language data are in `tessdata\`.
- **Python packages:** `requirements.txt` (includes Streamlit 1.40 or newer and Plotly).
- **No paid API, login or personal account.** Internet is needed once to install packages and download pretrained models.

## Install

```powershell
cd <project folder>
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Supplied data

Keep the assignment pack outside the project. It must contain `data\` (with `raw_pdfs`, `clean_corpus`, `matters`, `meetings`, `evaluation`, `references` and `required_inputs.json`).

```powershell
$env:VAIDH_ROOT="C:\path\to\Applied_AI_Student_Pack"
```

You can also type this folder into the app sidebar.

## Run the app

The ZIP includes prepared `artifacts\`, so the app can start directly:

```powershell
streamlit run app.py
```

Open `http://localhost:8501`.

| Tab | What to check |
|---|---|
| Documents | Extracted text, OCR, entities with sources, registry, upload |
| Search | Typed or petition-derived question, cited answer, filters, graph paths |
| Reranker | Training evidence, ablation and public scores |
| Compare | Petition against reply v1/v2, evidence, old citation, claims C01–C09 |
| Minutes | Client A documents, predicted roles, minutes with source passages |
| Dependability | Client separation, unreadable-PDF test, time and RAM |

## Prepare the index and reproduce results

Run from the project folder with the environment active. `<pack>` is the folder that contains `data\`.

```powershell
# Passages, registry, OCR, dense index, search evaluation
python scripts\01_prepare.py --root "<pack>"
python scripts\02_ocr_cer.py --root "<pack>"
python scripts\03_build_indexes.py
python scripts\04_eval_search.py --root "<pack>"

# Both reranker configurations, then the ablation evaluation
python scripts\07_train_reranker.py --root "<pack>"
python scripts\08_eval_rerank.py --root "<pack>"

# Graph off/on
python scripts\10_graph_eval.py --root "<pack>" --method hybrid
python scripts\11_graph_answer.py --root "<pack>"

# Meeting model (initial and fine-tuned) and Client A minutes
python scripts\12_train_meeting.py --root "<pack>"
python scripts\13_client_a_minutes.py --root "<pack>"

# Claim checks and performance
python scripts\16_conf_check.py
python scripts\17_perf.py --root "<pack>" --method hybrid --repeats 3
```

Other diagnostics: `05_diagnose.py`, `09_rerank_errors.py`, `14_confusions.py`, `15_error_examples.py`, `18_review_pairs.py`, `19_rank_of_reference.py`.

**Do not rerun `06_build_pairs.py` to reproduce results.** It creates draft pairs and may overwrite the reviewed file `artifacts\relevance_pairs_review.csv`.

## Models, downloads and preparation time

| Model | Use | Saved in |
|---|---|---|
| BGE-small | Dense embeddings (pretrained) | download cache; vectors in `artifacts\dense.npy` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker A and B (fine-tuned) | `artifacts\reranker_A`, `artifacts\reranker_B` |
| `distilbert-base-uncased` | Meeting roles (fine-tuned) | `artifacts\meeting_model` |

Pretrained weights download on first use (a few hundred MB in total). All trained checkpoints are included in the ZIP. Building the dense index took about 326 s on CPU for 6,243 passages. Meeting training is the longest step.

**Trained models.** The three trained model folders (`reranker_A`, `reranker_B`, `meeting_model`, about 395 MB) are hosted at: https://drive.google.com/file/d/1-OTGtQpX_QKVLQffdV-Sq61wJY6nKD6r/view?usp=sharing. Unzip the file into this project folder so the folders end up in `artifacts/`. Or reproduce them: `python scripts/07_train_reranker.py --root <pack>` (about 5 minutes on CPU) and `python scripts/12_train_meeting.py --root <pack>` (about 55 minutes).

## Training settings

- **Reranker:** pointwise weighted BCE, learning rate 2e-5, batch 8, seed 0, up to 5 epochs, length 320. Epochs chosen by validation MRR@5. A uses all negatives (77 rows); B drops hard negatives (35 rows). Method: Nogueira and Cho, https://arxiv.org/abs/1901.04085
- **Meeting model:** 12 labels, 3 preceding and 2 following spans, learning rate 5e-5, batch 16, seed 0, up to 4 epochs, length 192. Epoch 3 chosen on the dev meetings.
- **Relevance pairs:** 77 rows, 11 train-case questions, 13 positives; 4 questions (28 rows) held out by case family. Public questions, references and cases are excluded by code checks. Drafted with AI help and reviewed row by row.

## Results

| Measure | Result |
|---|---|
| OCR character error rate | English 0.00%, Hindi 1.30% (one page each) |
| Search Recall@5 / MRR@5 | Sparse 0.60/0.42, Dense 0.40/0.35, Hybrid 0.50/0.42 |
| Reranker Recall@5 / MRR@5 | Untrained 0.30/0.25, A 0.30/0.30, B 0.40/0.325 |
| Graph off and on (Q03, Q07, Q09) | Recall@5 1.00, MRR@5 0.73; no change |
| Claim checks | 9/9, false acceptance 0/6 |
| Meeting macro-F1 | Initial 0.025, fine-tuned 0.817 |
| Hybrid search time | 31.2 ms mean; cached repeats 0.007 ms |

Selected reranker: **A**. Validation MRR@5 was 1.00 for both, so it could not separate them; A includes hard negatives. Neither beat Hybrid.

## Graph records

`statute-contract-extract` and `sc-` IDs `2438a5933b0f5db1`, `8fcec41b4f558d04`, `03d72be4fab2889e`, `a2ed0c333c005b26`, `7e4e483983b04ca5`, `26aa2adfaf277f30`, `796c056cd27c4167`, `eca0bff456758075`, `8b9e5a05744ade23`, `1547e33699e24c0a`, `887310f2dedf93c5`. Links and supporting passages are saved in `artifacts\graph.json`.

## Client separation and versions

- Private files are read only from the active client's matter folder; cited versions are checked against the client's scope. Public law is shared.
- The registry keeps the original and corrected replies, so an old citation still opens the old copy and reports that a newer one exists.
- A result cache keyed by client and document hashes was tested in `scripts\17_perf.py`. **It is not used in the app.**

## Reset the demo

Stop Streamlit, then:

```powershell
Remove-Item -Recurse -Force artifacts\uploads -ErrorAction SilentlyContinue
Remove-Item -Force artifacts\registry.json -ErrorAction SilentlyContinue
python scripts\01_prepare.py --root "<pack>"
streamlit run app.py
```

Restarting also returns Client A to reply v1.

## Troubleshooting

| Problem | Fix |
|---|---|
| `pdftotext` or `tesseract` not found | Install it and add it to `PATH` |
| Hindi OCR fails | Check `tessdata\hin.traineddata` exists |
| Dense index missing | Run `03_build_indexes.py` |
| No reranker options | Run `07_train_reranker.py` |
| No roles or minutes | Run `12_train_meeting.py`, then `13_client_a_minutes.py` |
| Data not found | `VAIDH_ROOT` must be the folder that contains `data\` |

## Project layout

```text
app.py               Streamlit app
requirements.txt     Dependencies
report.pdf           Technical report
.streamlit/          Theme
vaidh/               Library modules (search, answer, graph, claims, registry, UI, etc.)
scripts/             01–19: preparation, training, evaluation, diagnostics
artifacts/           Index, checkpoints, pairs, logs, predictions, reports
tessdata/            OCR language data
```

## Assumptions

- A passage matches a reference if document and text version agree and the overlap covers at least half of the reference span or of the passage.
- Search filters exclude records with missing court or date metadata.
- Payment values and meeting statements are assertions, not established facts.
- The supplied corpus has no judgment PDFs, so judgments open as supplied text.
- A "cites" graph link means only that a section is mentioned.

## Limitations and unfinished work

- Answers are sentences selected by keyword overlap and may not directly answer the question. Opposing evidence is a heuristic.
- After the petition question (public case Q10) was refused, the sentence threshold was relaxed from 0.35 to 0.22 when fewer than three qualify, quoted party letters were skipped and conclusion-like sentences ranked first. Retrieval scores are unaffected.
- Neither reranker beat Hybrid; the validation set is too small and easy.
- The claim checker is rule-based and tested only on the nine supplied cases.
- The meeting model confuses some roles; for example, asserted payment dates appear as deadlines.
- Entity precision and recall were not measured.
- Uploaded files are registered but are not added to the document list or search. Rerunning `01_prepare.py` may remove their registry entries.
- The invoice question uses simple keyword matching on page 1.

## Reused tools and AI help

- **Reused:** Streamlit, Plotly, pandas, NetworkX, Poppler, Tesseract, PyTorch, Transformers, sentence-transformers, and the pretrained models above.
- **AI help:** Claude wrote or changed UI code and charts, upload registration, name detection, source-link views and the answer-selection change, and helped draft relevance pairs, the report and this README. I reviewed the relevance pairs and checked all six tabs in the running app.
