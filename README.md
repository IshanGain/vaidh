<div align="center">

# Vaidh

**A local legal document and evidence workspace for AI-assisted document analysis**

<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-Model_Training-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Model Training"></a>
<a href="https://huggingface.co/"><img src="https://img.shields.io/badge/Transformers-Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000" alt="Transformers Hugging Face"></a>
<a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit Application"></a>
<a href="#installation"><img src="https://img.shields.io/badge/Local-CPU_Only-2E7D32?style=for-the-badge&logo=cpu&logoColor=white" alt="Local CPU Only"></a>

</div>

Looking for a quick overview? See the [Simple README](SimpleREADME.md).

Vaidh is a local legal document and evidence workspace for the Applied AI Developer Assignment from Exploration Lab, IIT Kanpur. It provides document text extraction, source-linked named entities, shared-corpus search, passage reranking, graph-assisted retrieval, payment-document comparison, claim checking, meeting-role classification, generated minutes, and client separation.

The application is implemented with Streamlit and runs on a CPU. It uses no paid API, login, or production deployment. The system distinguishes party assertions from established facts and explicitly reports when supplied text is insufficient.

## Table of Contents

- [Assignment Coverage](#assignment-coverage)
- [System Overview](#system-overview)
- [Key Workflows](#key-workflows)
- [Installation](#installation)
- [Data Layout](#data-layout)
- [Running the Application](#running-the-application)
- [Application Features](#application-features)
- [Implementation Details](#implementation-details)
- [Training and Evaluation](#training-and-evaluation)
- [Measured Results](#measured-results)
- [Reproducibility](#reproducibility)
- [Client Separation and Source Identity](#client-separation-and-source-identity)
- [Performance and Failure Handling](#performance-and-failure-handling)
- [Repository Structure](#repository-structure)
- [Assumptions and Limitations](#assumptions-and-limitations)
- [Reset and Troubleshooting](#reset-and-troubleshooting)
- [Submission Checklist](#submission-checklist)

## Assignment Coverage

| Assignment area | Implementation | Primary files |
|---|---|---|
| PDF text extraction and OCR | Native Poppler extraction, OCR fallback, exact offsets, amount/date/reference entities | `vaidh/pdftext.py`, `scripts/02_ocr_cer.py` |
| Sparse, dense, and hybrid search | BM25, BGE embeddings, reciprocal rank fusion, metadata filters | `vaidh/search.py`, `scripts/03_build_indexes.py`, `scripts/04_eval_search.py` |
| Graph-assisted retrieval | NetworkX citation graph, supported `judgment -> section -> statute` paths | `vaidh/graph.py`, `scripts/10_graph_eval.py` |
| Passage reranking | Two frozen cross-encoder configurations and public evaluation | `scripts/07_train_reranker.py`, `scripts/08_eval_rerank.py` |
| Payment comparison | Dynamic extraction of status, amount, date, and exact evidence | `vaidh/payments.py`, `vaidh/claims.py` |
| Claim verification | Rule-based cited-evidence checking with active-matter permission gates | `vaidh/claims.py` |
| Meeting-role classification | DistilBERT with a 12-role label head and 3-before/2-after context | `scripts/12_train_meeting.py`, `vaidh/meetings.py` |
| Generated minutes | Role-based extraction of facts, decisions, actions, risks, documents, and deadlines | `vaidh/minutes.py`, `scripts/13_client_a_minutes.py` |
| Dependability | Document registry, versioned citations, isolated clients, failure checks | `vaidh/registry.py`, `vaidh/cache.py`, `app.py` |

## System Overview

```mermaid
flowchart LR
    A[PDF or supplied text] --> B[Document processing]
    B --> C[Registry and exact offsets]
    B --> D[Corpus passages]
    D --> E[BM25 sparse index]
    D --> F[BGE dense index]
    E --> G[Hybrid RRF]
    F --> G
    G --> H[Optional reranker]
    G --> I[Optional knowledge graph]
    H --> J[Cited extractive answer]
    I --> J
    J --> K[Streamlit UI]

    L[Client documents] --> M[Payment extraction]
    M --> N[Side-by-side comparison]
    L --> O[Claim checker]
    O --> P[Supported or unsupported decision]

    Q[Meeting spans] --> R[DistilBERT context classifier]
    R --> S[Role-labelled evidence]
    S --> T[Generated minutes]
```

### Component Responsibilities

```mermaid
flowchart TB
    subgraph Public corpus
        C1[documents.jsonl]
        C2[244 records]
        C3[Approximately 1 million words]
    end

    subgraph Search
        S1[Passage preparation]
        S2[BM25]
        S3[BGE dense vectors]
        S4[RRF fusion]
        S5[Cross-encoder reranker]
    end

    subgraph Client evidence
        D1[Client A PDFs]
        D2[Client B PDFs]
        D3[Public PDFs]
    end

    subgraph Outputs
        O1[Cited source sentences]
        O2[Comparison table]
        O3[Claim decisions]
        O4[Meeting roles and minutes]
    end

    C1 --> S1 --> S2
    S1 --> S3
    S2 --> S4
    S3 --> S4
    S4 --> S5 --> O1
    D1 --> O2
    D1 --> O3
    D1 --> O4
    D2 --> O2
    D3 --> O1
```

## Key Workflows

### Document Processing Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant APP as Streamlit app
    participant PDF as PDF tools
    participant REG as Document registry
    U->>APP: Select or upload a PDF
    APP->>PDF: Extract page text with pdftotext
    PDF-->>APP: Native text and exact offsets
    APP->>APP: Check text length and corruption
    alt Native text unusable
        APP->>PDF: Rasterise page and run Tesseract OCR
        PDF-->>APP: OCR text
    end
    APP->>APP: Apply rule-based amount, date, and reference entities
    APP->>REG: Check bytes and logical document identity
    REG-->>APP: Identical alias, new document, or corrected version
    APP-->>U: Text, entities, source offsets, and visible-page context
```

### Search and Answer Workflow

```mermaid
flowchart TD
    Q[Typed question or petition-derived question] --> F[Apply court, date, and document-type filters]
    F --> SP[BM25 candidates]
    F --> DE[Dense candidates]
    SP --> HY[Hybrid RRF ranking]
    DE --> HY
    HY --> OPT{Reranker or graph enabled?}
    OPT -->|Reranker| RR[Cross-encoder top-20 reordering]
    OPT -->|Graph| GR[Follow supported section citations]
    RR --> EV[Candidate passages]
    GR --> EV
    EV --> SE[Select short source sentences]
    SE --> AN[Extractive answer with offsets]
    AN --> SRC[Open exact source text]
```

The answer component selects source sentences rather than generating novel factual prose. A factual or legal statement is therefore traceable to a passage and character range. Opposing or limiting evidence is identified through explicit heuristic cues. If term coverage is insufficient, the app reports insufficient evidence instead of inventing an answer.

### Document Comparison and Claim Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant PAY as Payment extractor
    participant DOC as Petition and reply
    participant CMP as Comparison engine
    participant CK as Claim checker
    U->>PAY: Select petition and reply version
    PAY->>DOC: Read native text page 1
    PAY-->>CMP: Status, amount, date, and evidence offsets
    CMP-->>U: Side-by-side assertions and conflict status
    U->>CK: Select a statement and cited evidence
    CK->>CK: Check client permission
    CK->>DOC: Reload exact source and verify offsets
    CK-->>U: Supported, unsupported, or needs review
```

### Meeting Processing Workflow

```mermaid
flowchart LR
    A[Meeting transcript] --> B[Supplied semantic spans]
    B --> C[Speaker plus span text]
    B --> D[Three previous and two following spans]
    C --> E[DistilBERT input]
    D --> E
    E --> F[One of 12 role labels]
    F --> G[Confidence and source offsets]
    G --> H[Minutes builder]
    H --> I[Facts, decisions, actions, risks, documents, events, deadlines]
```

## Installation

### Required Software

- Windows 10 or 11
- Python 3.12 recommended
- Poppler, providing `pdftotext` and `pdftoppm`
- Tesseract OCR, providing `tesseract`
- English and Hindi Tesseract language data
- Sufficient disk space for downloaded model weights
- CPU only; no GPU was used for the measured implementation

### Python Environment

Run all commands from `C:\vaidh`, unless otherwise stated.

```powershell
cd C:\vaidh
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The application locates Poppler and Tesseract automatically on `PATH`, in WinGet package folders, `C:\Program Files\Tesseract-OCR`, or `C:\poppler`. The project also contains `tessdata\eng.traineddata` and `tessdata\hin.traineddata`.

`sentence-transformers`, Transformers, and PyTorch may download pretrained weights on first use. Internet access is therefore needed for first-time model setup, but the application does not require a paid API or personal account.

**Trained models.** The three trained model folders (`reranker_A`, `reranker_B`, `meeting_model`, about 395 MB) are hosted at: https://drive.google.com/file/d/1-OTGtQpX_QKVLQffdV-Sq61wJY6nKD6r/view?usp=sharing. Unzip the file into this project folder so the folders end up in `artifacts/`. Or reproduce them: `python scripts/07_train_reranker.py --root <pack>` (about 5 minutes on CPU) and `python scripts/12_train_meeting.py --root <pack>` (about 55 minutes).

Do not place the virtual environment in the submission ZIP.

## Data Layout

Vaidh expects a supplied assignment pack with this structure:

```text
<student-pack>\
  data\
    raw_pdfs\
    clean_corpus\
    matters\
      matter-a\
      matter-b\
    meetings\
    evaluation\
    references\
    required_inputs.json
```

Set the pack location once:

```powershell
$env:VAIDH_ROOT="C:\path\to\Applied_AI_Student_Pack"
```

You can alternatively enter the pack folder in the Streamlit sidebar. The pack must contain `data\`.

The implementation writes prepared artifacts to `C:\vaidh\artifacts`:

```text
artifacts\
  passages.jsonl
  dense.npy
  registry.json
  reranker_A\
  reranker_B\
  meeting_model\
  graph.json
  *_eval.json
  *_training_report.json
  meeting_predictions_initial.jsonl
  meeting_predictions_fine_tuned.jsonl
  client_a_minutes_fine_tuned.md
```

## Running the Application

```powershell
cd C:\vaidh
$env:VAIDH_ROOT="C:\path\to\Applied_AI_Student_Pack"
streamlit run app.py
```

Open `http://localhost:8501`.

The UI contains six tabs:

1. **Documents** - inspect text, entities, OCR, registry, uploads, and public source pages.
2. **Search** - run typed or petition-derived questions and benchmark retrieval.
3. **Reranker** - compare cross-encoder training evidence and public reranking results.
4. **Compare** - inspect payment assertions and claim decisions.
5. **Minutes** - view Client A documents, semantic-role predictions, model metrics, and minutes.
6. **Dependability** - inspect client separation, failure handling, latency, and RAM.

## Application Features

### Documents Tab

- Native extraction by physical PDF page, where page 1 is the PDF viewer page rather than a printed label.
- OCR fallback for empty or corrupted native text.
- Native text and OCR output with exact source offsets.
- Rule-based NER for INR/₹ amounts, named dates, law references, and section mentions.
- Entity and OCR source spans that open highlighted context.
- Document registry for identical duplicates, corrected copies, and aliases.
- Original and corrected reply versions without overwriting old citations.
- Legal corpus record and exact-page viewer.
- A document upload panel that classifies files under the active client scope.

### Search Tab

- BM25 sparse search.
- BGE-small dense embeddings.
- Hybrid Reciprocal Rank Fusion with `rrf_k=60`.
- Court, decision-date, and document-type filters applied before ranking.
- Missing metadata reported rather than silently interpreted.
- Petition-derived questions generated from the petition text.
- 3-5 sentence extractive answers with source links.
- Opposing or limiting evidence when the heuristic finds relevant opposition cues.
- Graph expansion for a selected 10-15 record experiment.
- Retrieval evaluation for all ten public search cases.

The answer is extractive. Each displayed sentence is taken from a ranked passage and retains its document ID and character offsets.

### Reranker Tab

- 77 checked relevance-pair rows over 11 distinct questions.
- Validation held out as whole case families.
- All public evaluation questions and public reference passages excluded from training.
- Pointwise BCE cross-encoder training.
- Configuration A: all easy and hard negatives.
- Configuration B: hard-negative rows labelled 0 removed.
- Base model, learning rate, batch size, seed, maximum epochs, and loss kept fixed across configurations.
- Validation MRR@5 used for epoch selection.
- Both frozen models retrained on all checked pairs before public evaluation.

### Compare Tab

- Dynamic extraction from the selected petition and reply.
- Fields displayed side by side:
  - payment status,
  - amount received or paid,
  - receipt or payment date.
- Missing petition dates remain `missing`; they are not copied from the reply or inferred from an invoice.
- Exact sentence evidence and PDF page/character offsets for each assertion.
- A counterfactual check for 28 March versus 30 March evidence.
- Nine supplied claim/evidence test cases C01-C09.
- Accuracy, false acceptance rate, decision counts, and exact reasons.

Payment values are party assertions, not a court finding or proof that a transfer occurred.

### Minutes Tab

- Initial and fine-tuned 12-role comparisons.
- Macro-F1, micro-F1, support, precision, recall, and F1 by role.
- Predicted roles for Client A meeting spans.
- Confidence values and source passage links.
- Structured minutes for facts, decisions, required documents, actions, risks, questions, events, and deadlines.
- Owners and deadlines stay `not stated` unless the transcript explicitly supplies them.
- Revised and rejected decisions are preserved as context rather than converted into active work.

### Dependability Tab

- Client A and Client B isolation checks.
- Shared public-law access.
- Original and corrected reply selection.
- Old-citation behaviour after a correction.
- Cache-key isolation by client and document hashes was checked in the performance script.
- Corrupt-PDF failure simulation.
- Baseline, warm-cache, and repeated-cache latency measurements.
- Process RSS memory and quality checks.

## Implementation Details

### Passage Index

`01_prepare.py` builds passages without recleaning the corpus. Every passage retains:

- a document ID,
- exact start and end character offsets,
- a title,
- court and date metadata when available,
- document type,
- a SHA-256 text hash.

The first preparation run produced 6,243 passages over 244 source records and approximately 1 million words.

```mermaid
flowchart LR
    R[documents.jsonl] --> P[Passage split]
    P --> I{Record metadata}
    I -->|Court, date, type| M[Metadata-preserving passage]
    I -->|Missing| U[Missing metadata flag]
    M --> BM[BM25]
    M --> VE[BGE embeddings]
```

### Retrieval Matching Rule

For public retrieval evaluation, a passage matches a supplied reference only when all of the following are true:

- document IDs match,
- text SHA-256 values match,
- character overlap exists,
- overlap covers at least 50% of the reference span or at least 50% of the passage.

Top-five results are deduplicated by the passage ranking process. Recall counts every known reference once. MRR uses the position of the first matching reference.

### Graph Construction

The graph experiment uses one fixed set of 12 or more public records. Supported relationships are extracted only from supplied text. The implementation stores:

- judgment nodes,
- statute-section nodes,
- exact supporting passage IDs,
- page-independent character offsets for corpus text,
- ambiguous mentions that remain unlinked.

The relationship is recorded as `cites`, which means that the judgment mentions the section. It does not assert court agreement or establish current law.

```mermaid
flowchart LR
    J[Judgment record] -->|text-supported cites link| S[Indian Contract Act Section 74]
    S -->|exact passage offsets| E[Statute extract]
    J -->|text-supported cites link| T[Indian Contract Act Section 56]
    T -->|exact passage offsets| H[Statute extract]
```

Graph expansion is still subject to the same court, date, and document-type filters. The supplied graph implementation blocks statutes under filters that require court or date metadata the statute record does not have.

### Reranker Training

```mermaid
flowchart TD
    D[Draft pairs from train records] --> H[Human review]
    H --> V[At least three validation questions in at least two families]
    V --> SEL[Select epoch by mean validation MRR@5]
    H --> A[Configuration A: all negatives]
    H --> B[Configuration B: remove hard negatives labelled 0]
    SEL --> A
    SEL --> B
    A --> RET[Retrain on all checked pairs]
    B --> RET
    RET --> FREEZE[Freeze both checkpoints]
    FREEZE --> PUBLIC[Evaluate on Q01-Q10 once]
```

Public references, public reference text, and public reference documents are checked out of the pair-building data. The script also verifies that validation and training case families do not overlap.

### Meeting-Role Model

The initial model uses the same DistilBERT architecture, 12-label mapping, span boundaries, and context window as the fine-tuned model, but a freshly initialised classification head.

The fine-tuned model uses:

- `distilbert-base-uncased`
- learning rate `5e-5`
- batch size `16`
- seed `0`
- maximum 4 epochs
- maximum sequence length `192`
- the target span plus 3 preceding spans and 2 following spans
- best dev macro-F1 epoch for the final checkpoint

## Training and Evaluation

### OCR

The synthetic English and Hindi scans are compared against supplied reference text. Text normalisation is applied consistently to both prediction and reference. CER is `(substitutions + deletions + additions) / reference characters`; lower is better.

### Search

Sparse, dense, and hybrid methods use the same ten public cases, filters, corpus, and matching rule. Task 2 reports one metric consistently: Recall@5 and MRR@5 are both present in the saved artifacts.

### Reranking

Task 3 uses Recall@5 and MRR@5 for every method. The rerankers score the same top-20 Hybrid candidate pool; public questions and pools stay fixed. Reordering cannot improve Recall@5 if the relevant passage is absent from the pool.

### Claim Checking

Claim accuracy is the number of exact decisions matching the reference divided by nine claims. False acceptance is the share of unsupported claims incorrectly marked supported.

### Meeting Classification

Each supplied span belongs to exactly one of 12 roles. Evaluation spans are pooled across the ten public meetings, per-class F1 is calculated, and the 12 per-class values are averaged equally to produce macro-F1.

### Latency

Latency is request time per operation. Repeated cache-hit measurements are reported separately from cold misses. Baseline and optimised runs use the same corpus and requests.

## Measured Results

These are measured project results, not assignment targets.

### Document and Search Metrics

| Check | Result |
|---|---:|
| English synthetic OCR, 318 reference characters | CER 0.000%, 0 edits |
| Hindi synthetic OCR, 307 reference characters | CER 1.303%, 4 edits |
| Sparse, Q01-Q10 | Recall@5 0.60, MRR@5 0.42 |
| Dense, Q01-Q10 | Recall@5 0.40, MRR@5 0.35 |
| Hybrid RRF, Q01-Q10 | Recall@5 0.50, MRR@5 0.42 |
| Hybrid top-20 pool, relevant reference present | 6 of 10 questions |

The source index covers 244 records and approximately 1 million words. Dense search does not necessarily improve passage-level retrieval on this corpus.

### Reranker Metrics

| Method | Recall@5 | MRR@5 |
|---|---:|---:|
| Hybrid baseline | 0.50 | 0.42 |
| Hybrid plus untrained cross-encoder | 0.30 | 0.25 |
| Hybrid plus reranker A, all negatives | 0.30 | 0.30 |
| Hybrid plus reranker B, hard negatives removed | 0.40 | 0.325 |

Validation MRR@5 was saturated at 1.000 for both configurations and the zero-shot model, so public-score performance could not separate them. The selected reranker is **A** because it retains all negative examples, including hard negatives; epoch 1 was selected under the fixed tie-break rule. Reranker B improved Q03 slightly but did not improve the ten-question average beyond Hybrid.

### Graph Metrics

| Case | Graph off | Graph on |
|---|---|---|
| Q03 | Recall@5 1.00, MRR@5 1.00 | 1.00, 1.00 |
| Q07 | Recall@5 1.00, MRR@5 0.20 | 1.00, 0.20 |
| Q09 | Recall@5 1.00, MRR@5 1.00 | 1.00, 1.00 |

Q03 could not retrieve the statute through the graph because statute metadata has no court/date fields and the question filter requires them. Q07 did not find a graph-supported Section 56 extract. Q09 had no judgment start point under its document-type filter. No graph linkage changed public scores.

### Claim and Meeting Metrics

| Check | Result |
|---|---:|
| Claim accuracy, C01-C09 | 9/9 |
| False acceptance rate | 0/6 unsupported claims |
| Supported claims accepted | 3/3 |
| Initial meeting macro-F1 | 0.025 |
| Fine-tuned meeting macro-F1 | 0.817 |
| Initial public evaluation accuracy | 0.125 |
| Fine-tuned public evaluation accuracy | 0.807 |

The claim rule set was built around the supplied cases and should not be treated as general legal reasoning. Meeting epoch 3 was selected on the dev split with dev macro-F1 0.827.

### Performance Metrics

The cache benchmark used an in-memory result cache in `vaidh/cache.py`; this cache is not used by the application.

| Hybrid search mode | Mean | Median |
|---|---:|---:|
| Baseline, 3 x 10 requests | 31.2 ms/query | 31.0 ms/query |
| Cache first pass, 1 x 10 requests | 31.8 ms/query | 30.2 ms/query |
| Cache repeated requests, 2 x 10 requests | 0.007 ms/query | 0.005 ms/query |

Quality remained unchanged: top-five passages were identical and Hybrid Recall@5/MRR@5 remained 0.50/0.42. The measured hybrid process RSS was approximately 614 MiB. A cache hit is fast but does not represent cold-start latency.

## Reproducibility

The commands below run in `C:\vaidh` from the activated virtual environment.

| Step | Command | Output |
|---|---|---|
| Prepare passages and registry | `python scripts/01_prepare.py --root "<pack>"` | `passages.jsonl`, `registry.json` |
| OCR and CER | `python scripts/02_ocr_cer.py --root "<pack>"` | `ocr_cer.json` |
| Build dense index | `python scripts/03_build_indexes.py` | `dense.npy` |
| Evaluate search | `python scripts/04_eval_search.py --root "<pack>"` | `search_eval.json` |
| Diagnose search ranks | `python scripts/05_diagnose.py --root "<pack>"` | rank diagnostics |
| Build relevance drafts | `python scripts/06_build_pairs.py --root "<pack>"` | pair JSONL and CSV |
| Train rerankers | `python scripts/07_train_reranker.py --root "<pack>"` | reranker checkpoints and report |
| Evaluate rerankers | `python scripts/08_eval_rerank.py --root "<pack>"` | `rerank_eval.json` |
| Analyze reranker errors | `python scripts/09_rerank_errors.py --root "<pack>"` | ranked error analysis |
| Graph off/on evaluation | `python scripts/10_graph_eval.py --root "<pack>" --method hybrid` | `graph.json`, `graph_eval.json` |
| Graph answer example | `python scripts/11_graph_answer.py --root "<pack>"` | graph answer evidence |
| Train meeting model | `python scripts/12_train_meeting.py --root "<pack>"` | meeting checkpoint, predictions, CSV, report |
| Generate Client A minutes | `python scripts/13_client_a_minutes.py --root "<pack>"` | fine-tuned minutes artifacts |
| Meeting confusion analysis | `python scripts/14_confusions.py` | confusion counts |
| Meeting error examples | `python scripts/15_error_examples.py "<pack>"` | example errors |
| Claim and citation checks | `python scripts/16_conf_check.py` | counterfactual and claim diagnostics |
| Measure cache | `python scripts/17_perf.py --root "<pack>" --method hybrid --repeats 3` | `perf.json`, `perf_checks.json` |

Additional review and ranking utilities:

```powershell
python scripts/18_review_pairs.py
python scripts/19_rank_of_reference.py --root "<pack>"
```

The pair-building script creates proposals in `artifacts/relevance_pairs_review.csv`. Human review of labels is required before reranker training. Do not rerun `06_build_pairs.py` to reproduce the reported results because it creates draft pairs and may overwrite the reviewed CSV.

### Recreate the Full Report

```powershell
python scripts/01_prepare.py --root "<pack>"
python scripts/02_ocr_cer.py --root "<pack>"
python scripts/03_build_indexes.py
python scripts/04_eval_search.py --root "<pack>"
python scripts/07_train_reranker.py --root "<pack>"
python scripts/08_eval_rerank.py --root "<pack>"
python scripts/10_graph_eval.py --root "<pack>" --method hybrid
python scripts/11_graph_answer.py --root "<pack>"
python scripts/12_train_meeting.py --root "<pack>"
python scripts/13_client_a_minutes.py --root "<pack>"
python scripts/17_perf.py --root "<pack>" --method hybrid --repeats 3
```

Meeting training is the longest CPU step in the supplied workflow. Reranker training and dense embedding creation must be completed before their corresponding UI features are available.

## Client Separation and Source Identity

Client isolation is implemented primarily through matter-folder filtering and scope checks:

```mermaid
flowchart TD
    C[Active client] -->|A or B| P[Private matter folder]
    C --> PUB[Public legal library]
    P --> DOC[Allowed private documents]
    PUB --> DOCS[Allowed public documents]
    DOC --> UI[Scoped UI outputs]
    DOCS --> UI
```

The cache benchmark in `scripts/17_perf.py` used a key that includes:

- active client,
- client document SHA-256 hashes,
- search method,
- question,
- filters,
- index version.

Therefore, changing clients or changing a reply document produces a different benchmark cache key. The cache is not used by the application.

The document registry stores:

- logical document ID,
- client/public scope,
- file path,
- byte SHA-256,
- version ID,
- aliases,
- superseding version.

An old citation contains the old document version and remains openable. The registry reports whether a newer copy exists. The UI does not silently redirect an old citation to the corrected document.

The Hindi duplicate is handled as the same physical content in the duplicate filename alias when it shares the same bytes and scope.

## Performance and Failure Handling

### Corrupt or Missing Files

If a PDF cannot be read:

- the UI reports `native_extract` or another named failing step,
- it does not return fabricated text,
- OCR fallback is used only when the native page is empty/corrupt or native extraction fails,
- the deliberate unreadable-PDF test writes a temporary file and reports the extraction diagnostic.

If a model is unavailable, the application can fall back to:

- Sparse BM25 search,
- rule-based extraction and claim checking,
- an explicit UI message identifying the missing model directory or checkpoint.

### Growth Considerations

As the corpus grows, BM25 scoring and dense vector matrix operations will likely grow before graph traversal or reranker training. BM25 cost can grow with index size and query length. Dense retrieval requires storing and scanning vectors, and reranking cost grows with candidate pool size.

## Repository Structure

The repository separates the application entry point, reusable library modules, reproducible scripts, generated artifacts, OCR data, and private local environment state.

```text
Vaidh/
|
|-- .git/                               Git repository metadata
|-- .gitignore                          Local, private, cache, and environment exclusions
|-- .streamlit/
|   \-- config.toml                     Streamlit theme configuration
|-- .venv/                              Local Python environment, excluded by Git
|
|-- app.py                              Streamlit application entry point
|-- requirements.txt                    Pinned Python dependencies
|-- README.md                           Setup, architecture, metrics, and submission guide
|-- SimpleREADME.md                     Quick overview and demo guide
|-- docs/
|   \-- Vaidh Technical Report.pdf      Technical report
|
|-- vaidh/                              Reusable application library
|   |-- __init__.py                     Package marker
|   |-- answer.py                       Extractive answer selection and citations
|   |-- cache.py                        Benchmark-only client- and document-scoped search cache
|   |-- check_template.py               Template and reference checking utility
|   |-- chunking.py                     Corpus passage construction
|   |-- claims.py                       Cited claim-verification rules
|   |-- extras.py                       Upload and source-display helpers
|   |-- graph.py                        Supported NetworkX relationship graph
|   |-- meetings.py                     Meeting data loading, context, and metrics
|   |-- minutes.py                      Semantic-role to structured-minutes conversion
|   |-- payments.py                     Dynamic payment amount/status/date extraction
|   |-- pdftext.py                      Poppler extraction and Tesseract OCR
|   |-- registry.py                     Document identity and version registry
|   |-- search.py                       BM25, dense, hybrid, filters, and matching
|   \-- ui.py                           Streamlit layout and Plotly chart helpers
|
|-- scripts/                            Preparation, training, evaluation, and diagnostics
|   |-- 01_prepare.py                   Corpus passages and document registry
|   |-- 02_ocr_cer.py                   Synthetic OCR extraction and CER
|   |-- 03_build_indexes.py             Dense BGE embedding index
|   |-- 04_eval_search.py               Sparse/dense/hybrid public evaluation
|   |-- 05_diagnose.py                  Per-question retrieval diagnostics
|   |-- 06_build_pairs.py               Draft relevance-pair dataset
|   |-- 07_train_reranker.py            Reranker ablation and frozen checkpoints
|   |-- 08_eval_rerank.py               Public reranker Recall@5/MRR@5
|   |-- 09_rerank_errors.py             Reranked result error analysis
|   |-- 10_graph_eval.py                Graph off/on retrieval comparison
|   |-- 11_graph_answer.py              Graph-supported answer example
|   |-- 12_train_meeting.py             Initial and fine-tuned meeting models
|   |-- 13_client_a_minutes.py          Client A minute generation
|   |-- 14_confusions.py                Meeting-role confusion analysis
|   |-- 15_error_examples.py            Meeting prediction examples
|   |-- 16_conf_check.py                Controlled claim/citation checks
|   |-- 17_perf.py                      Cache latency and RAM benchmark
|   |-- 18_review_pairs.py              Relevance-pair review workflow
|   \-- 19_rank_of_reference.py         Reference rank diagnostic
|
|-- artifacts/                          Generated, measured, and reviewable outputs
|   |-- passages.jsonl                  Prepared legal-corpus passages
|   |-- dense.npy                       Dense passage embeddings
|   |-- registry.json                   Document identities and versions
|   |-- graph.json                      Graph records, links, and ambiguities
|   |-- graph_eval.json                 Graph off/on public scores
|   |-- search_eval.json                Sparse/dense/hybrid per-case scores
|   |-- rerank_eval.json                Hybrid and reranker public scores
|   |-- reranker_training_report.json   Reranker validation and ablation logs
|   |-- reranker_A/                     All-negative reranker checkpoint
|   |   |-- config.json
|   |   |-- model.safetensors
|   |   |-- tokenizer.json
|   |   \-- tokenizer_config.json
|   |-- reranker_B/                     Hard-negative-removal reranker checkpoint
|   |   |-- config.json
|   |   |-- model.safetensors
|   |   |-- tokenizer.json
|   |   \-- tokenizer_config.json
|   |-- meeting_training_report.json    Meeting epoch and public metrics
|   |-- meeting_per_class.csv           Per-role initial/fine-tuned metrics
|   |-- meeting_predictions_initial.jsonl
|   |-- meeting_predictions_fine_tuned.jsonl
|   |-- meeting_model/                  Fine-tuned DistilBERT checkpoint
|   |   |-- config.json
|   |   |-- model.safetensors
|   |   |-- tokenizer.json
|   |   \-- tokenizer_config.json
|   |-- relevance_pairs.jsonl           Draft relevance-pair records
|   |-- relevance_pairs_review.csv      Human-reviewable relevance pairs
|   |-- relevance_pairs_review.orig.csv Original draft CSV retained for review
|   |-- review_progress.json            Pair-review progress state
|   |-- client_a_minutes_fine_tuned.md  Source-linked meeting minutes
|   |-- client_a_minutes_fine_tuned.json
|   |-- ocr_cer.json                    OCR predictions and CER results
|   |-- perf.json                       Before/after latency and RAM results
|   |-- perf_checks.json                Cache quality and isolation checks
|   \-- uploads/                        Runtime client-upload storage
|
|-- tessdata/
|   |-- eng.traineddata                 English Tesseract OCR model
|   \-- hin.traineddata                 Hindi Tesseract OCR model
```

The assignment pack is kept outside this repository when possible:

```text
<student-pack>/
|-- data/
|   |-- raw_pdfs/                      Supplied source PDF files
|   |-- clean_corpus/                 244-record legal corpus and splits
|   |   |-- documents.jsonl
|   \   \-- splits.jsonl
|   |-- matters/
|   |   |-- matter-a/                 Private Client A PDFs
|   |   \-- matter-b/                 Private Client B PDFs
|   |-- meetings/
|   |   |-- train.jsonl
|   |   |-- dev.jsonl
|   |   |-- public_eval.jsonl
|   |   |-- label_schema.json
|   |   |-- ANNOTATION_GUIDE.md
|   |   \-- *.txt                     Full meeting transcripts
|   |-- evaluation/
|   |   |-- retrieval_queries.jsonl
|   |   \-- retrieval_reference_passages.jsonl
|   |-- references/
|   |   |-- review_example.json
|   |   \-- claim_checks.jsonl
|   \-- required_inputs.json           Required PDFs and pages
|
\-- legal-corpus and private data files
```

### Root Files

| Path | Responsibility |
|---|---|
| `.git/` | Local Git repository metadata; never include in application or environment bundles |
| `.gitignore` | Excludes virtual environments, private supplied data, generated artifacts, uploads, secrets, caches, logs, and backups |
| `.streamlit/config.toml` | Applies the project's local Streamlit theme |
| `app.py` | Streamlit entry point for document, search, reranker, comparison, minutes, and dependability views |
| `requirements.txt` | Reproducible direct Python dependency versions |
| `README.md` | Installation, data layout, implementation, metrics, reproduction, and submission instructions |

### Library Module Map

| Module | Main responsibility |
|---|---|
| `vaidh/pdftext.py` | Poppler native extraction, Tesseract OCR, corrupt-text detection, page offsets |
| `vaidh/registry.py` | Identical duplicate, corrected copy, alias, scope, and version management |
| `vaidh/chunking.py` | Passage creation with document IDs and exact character offsets |
| `vaidh/search.py` | BM25, dense embeddings, Reciprocal Rank Fusion, filters, and reference matching |
| `vaidh/answer.py` | Extractive source-sentence selection and opposing-evidence heuristics |
| `vaidh/graph.py` | NetworkX citation graph and graph expansion with filter checks |
| `vaidh/payments.py` | Dynamic status, amount, date, and source-span extraction |
| `vaidh/claims.py` | Exact cited-evidence reload and supported/unsupported/needs-review decisions |
| `vaidh/meetings.py` | Supplied span loading, context construction, role labels, and macro-F1 |
| `vaidh/minutes.py` | Conversion of predicted roles into structured, source-linked minutes |
| `vaidh/cache.py` | Benchmark-only search-result caching keyed by client, documents, query, filters, and index |
| `vaidh/ui.py` | Shared Streamlit styles, tables, and Plotly visualisations |

### Scripts and Artifact Flow

```mermaid
flowchart LR
    P[01 Prepare] --> A[passages and registry]
    O[02 OCR CER] --> J[OCR report]
    A --> D[03 Dense index]
    A --> S[04 Search evaluation]
    D --> S
    A --> PR[06 Relevance drafts]
    PR --> RR[07 Reranker training]
    RR --> RE[08 Reranker evaluation]
    A --> GR[10 Graph evaluation]
    ME[12 Meeting training] --> MP[13 Meeting minutes]
    S --> PF[17 Performance benchmark]
```

The `artifacts/` directory contains reproducible products and evidence for review. `.gitignore` excludes artifacts so private uploads and large model/checkpoint files are not committed accidentally. For submission, include the required reports, reviewed relevance pairs, logs, predictions, and model checkpoints or exact reproduction instructions in the code ZIP without including the virtual environment or supplied private data.

The supplied `data/` directory is external and should not be committed. Local virtual-environment and backup files are also excluded through [`.gitignore`](/c:\vaidh\.gitignore).

## Assumptions and Limitations

- Court, date, and document-type metadata is incomplete for some corpus records. A filter excludes a record with missing metadata rather than matching it with unknown values.
- Statute extracts have missing court/date metadata. They are searchable when no court/date filter is required.
- Corpus judgments open supplied text, because the public corpus provides no judgment PDFs.
- The graph uses a small 12-record experiment, not a complete corpus graph.
- Q09 is fixed to `document_type=statutory_extract` and has no court/date filter.
- The reranker dataset was reviewed for 77 rows over 11 questions. The public assignment set is small and held out from pair-building and training.
- Validation was unable to separate reranker configurations, as both achieved saturated MRR@5.
- The reranker did not outperform Hybrid on the ten public cases.
- The claim checker is rule-based and evaluated only on the nine supplied cases.
- OCR was measured on one synthetic English page and one synthetic Hindi page.
- The entity extractor is rule-based and has not been evaluated against a fully annotated NER reference set.
- Meeting model results inherit 337-span public evaluation limitations and span-segmentation assumptions.
- The fine-tuned meeting model had 65 public evaluation errors. Important confusions include `DOCUMENT_STATUS -> FACT`, `DECISION -> OTHER`, and `DECISION -> ACTION_ITEM`.
- Answers are sentences selected by keyword overlap and may not directly answer the question. Opposing evidence is identified by a heuristic.
- After petition question Q10 was refused, the answer threshold was relaxed from 0.35 to 0.22 if fewer than three sentences qualified; quoted party letters were skipped and conclusion-like sentences were ranked first. Retrieval scores are unaffected.
- Uploaded files are registered but are not added to the document list or search. Re-running `01_prepare.py` may remove their registry entries.
- The invoice question uses simple keyword matching on page 1.
- Entity precision and recall have not been measured.
- Generated minutes may contain model errors. Source offsets and confidence values are shown to support review.
- Search answers are not legal advice and do not establish which side's payment assertion is true.
- Repeated cache timings exclude cold model loading unless explicitly labelled.

The README reports negative and unchanged results rather than representing weak experiments as improvements.

## Reset and Troubleshooting

### Reset the Demo

Stop Streamlit, remove generated results only if they need to be rebuilt, then rerun preparation:

```powershell
Remove-Item -Force artifacts\registry.json, artifacts\perf.json, artifacts\perf_checks.json -ErrorAction SilentlyContinue
python scripts\01_prepare.py --root "<pack>"
streamlit run app.py
```

Rebuild `dense.npy`, reranker checkpoints, and meeting model only if those files are missing or need reproduction.

### Common Errors

| Error | Check |
|---|---|
| `pdftotext not found` | Install Poppler and ensure `pdftotext.exe` is on `PATH` or in a supported install folder |
| `tesseract not found` | Install Tesseract; verify `tesseract.exe` |
| Hindi OCR language missing | Ensure `tessdata\hin.traineddata` exists and `TESSDATA_PREFIX` resolves to `C:\vaidh\tessdata` |
| Dense index not built | Run `python scripts/03_build_indexes.py` |
| Missing passages | Run `python scripts/01_prepare.py --root "<pack>"` |
| Missing reranker UI option | Reproduce rerankers with `07_train_reranker.py` |
| Missing meeting roles or minutes | Reproduce the meeting checkpoint with `12_train_meeting.py`, then run `13_client_a_minutes.py` |
| Wrong pack | Set `VAIDH_ROOT` to the directory that directly contains `data\` |
| Cached result seems stale | The benchmark cache is not used by the app; restart Streamlit after document or index changes |

## Submission Checklist

### Demo Video

Record 3-4 minutes showing:

- document text or OCR and an opened entity source,
- typed or petition-derived legal search,
- graph evidence and Hybrid/reranker results,
- payment comparison and claim-check counterfactual,
- meeting roles and Client A minutes,
- one client-separation check,
- one handled problem or limitation.

### Technical Report

Keep the technical report at no more than two pages inside the ZIP. Include main implementation choices, assumptions, metrics, limitations, and reuse of AI tools or pretrained libraries.

### Code ZIP

Include:

- source code and this README,
- `requirements.txt`,
- preparation, training, and evaluation scripts,
- at least 60 checked relevance-pair examples,
- reranker and meeting model checkpoints or exact reproduction instructions,
- logs, predictions, reports, and CSVs,
- model download details and preparation time,
- no virtual environment folders,
- no API keys, passwords, personal accounts, or confidential files.

### Handwritten Answer Guide

Prepare one PDF containing ten numbered answers of 2-4 lines each. Every answer should cite an implementation file and an artifact, source ID, row, log entry, or prediction. Cover:

1. a PDF/page, source phrase, extracted text, and extraction check or fix,
2. duplicate comparison and old/new citation behavior,
3. Sparse, Dense, and Hybrid first document IDs for one query,
4. an examined graph path and graph-off/on averages,
5. one hard-negative pair, source, label reason, and public-case exclusion check,
6. two reranker or ablation runs and the one changed choice,
7. original/corrected 28 March claim decisions and petition missing-date value,
8. meeting fine-tuning change and a context-sensitive role example,
9. A's current reply date, old citation, B's invoice result, and isolation code,
10. one tested optimisation and before/after quality, time, RAM, and run count.

### AI Assistance Disclosure

The project uses reused pretrained models and third-party libraries. Claude wrote or changed UI code and charts, upload registration, name detection, source-link views, and the answer-selection change. It also helped draft relevance pairs, the report, and this README. The relevance pairs were reviewed row by row, and all six app tabs were checked in the running application.
