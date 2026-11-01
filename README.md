# MedAssist

**Grounded, citation-first RAG assistant for medical device service manuals.**

MedAssist lets biomedical engineers and technicians upload manufacturer PDF manuals and ask
questions about device operation, alarms, troubleshooting, preventive maintenance, specifications
and safety instructions. Every answer is retrieved from the indexed documentation and carries
document + page citations. When the manuals do not contain the answer, MedAssist refuses instead
of guessing.

![Python](https://img.shields.io/badge/Python-3.10%2B-0B2545)
![Streamlit](https://img.shields.io/badge/Streamlit-1.66-0B2545)
![ChromaDB](https://img.shields.io/badge/Vector%20store-ChromaDB-1B4965)
![Tests](https://img.shields.io/badge/tests-42%20passing-0F7B4F)

> MedAssist is a **technical documentation assistant**, not a medical diagnosis system. It does not
> provide clinical or patient-care advice. See [Safety disclaimer](#safety-disclaimer).

---

## Overview

| | |
|---|---|
| **Product** | MedAssist — medical device documentation intelligence |
| **Skill demonstrated** | Hybrid RAG (dense + BM25 + RRF), grounding validation, source attribution, LLM integration, evaluation |
| **LLM** | Gemini (`google-genai`), configurable model; extractive fallback when no key is configured |
| **Vector store** | ChromaDB (persistent, local) |
| **Embeddings** | Sentence Transformers `all-MiniLM-L6-v2` (CPU-friendly) |
| **Keyword search** | BM25 (`rank_bm25`) with error-code-aware tokenisation |
| **Frontend** | Streamlit, white/navy healthcare theme, six pages |

---

## Problem statement

Medical device manuals are long, poorly structured PDFs. When a pump throws `E-101` at 2 a.m., a
technician needs the manufacturer's documented cause and procedure — not a generic language-model
guess. Wrong error-code interpretations, invented maintenance intervals and improvised repair steps
are safety hazards, and a plausible-sounding hallucination is worse than "not documented".

General-purpose chatbots fail here for three reasons:

1. **No access to the local documentation** — the answer is not in the model's weights.
2. **Unverifiable claims** — no page-level citation means no way to check the source.
3. **Overconfident fabrication** — device-specific codes and procedures are exactly what LLMs invent.

MedAssist addresses this with retrieval over the uploaded manuals, a hybrid ranking pipeline, a
grounding layer that can refuse to answer, and mandatory citations in a structured prompt.

---

## Features

### 1. Document ingestion
- PDF upload (multi-file) with PyMuPDF text extraction.
- Page-level metadata preserved: **every chunk knows its document and 1-based page number**.
- Configurable chunk size/overlap (`CHUNK_SIZE`, `CHUNK_OVERLAP`), page-bounded chunking so citations
  never cross a page.
- SHA-256 content hashing: re-uploading the same manual is detected and **skipped** (no duplicate chunks).
- Clear failures for invalid, empty, password-protected or text-less (scanned) PDFs.
- Document library with per-document chunks, pages, size and deletion.

### 2. Hybrid retrieval
- **Dense**: Sentence Transformers + ChromaDB cosine search.
- **Sparse**: BM25 with tokenisation that keeps `E-101` searchable as `e-101` **and** `e101`.
- **Fusion**: Reciprocal Rank Fusion (`score = Σ weight / (k + rank)`), configurable weights and `k`.
- **Optional reranking**: cross-encoder second stage, toggleable in the UI and via `ENABLE_RERANKER`.
- Modular, independently testable components (`retrieval/*`).

### 3. Grounded generation with Gemini
- Structured system prompt that restricts the model to the provided passages, forbids inventing
  codes/procedures, requires `[S1]`-style citations, and mandates an `INSUFFICIENT_EVIDENCE` reply
  when the context is inadequate.
- Task-specific prompt addenda for general Q&A, error codes and maintenance.
- API failures (missing key, bad key, quota, timeout, empty/blocked response) are handled and
  downgrade gracefully to verbatim manual excerpts.

### 4. Error Code Intelligence
- Exact, format-insensitive code match (`E-101` = `e101` = `E 101`) fused with semantic context.
- If the literal code is absent from every manual, the answer is refused with an escalation message —
  similar-looking codes are never substituted.
- Lists codes detected in the indexed manuals for one-click lookup.

### 5. Maintenance Assistant
- Dedicated task prompt for schedules, inspections, intervals, replacements and safety instructions.
- Safety-relevant context triggers an escalation banner ("qualified personnel only").
- Undocumented maintenance requests are refused.

### 6. Grounding and safety validation
- Configurable minimum semantic similarity (`MIN_RETRIEVAL_SCORE`) and minimum supporting passages.
- **Lexical agreement gate**: semantic similarity alone never unlocks an answer — at least one
  meaningful query term must appear in the retrieved passages unless similarity is unusually high
  (`LEXICAL_BYPASS_SIMILARITY`).
- Post-generation checks: unresolved citations are stripped, uncited dangerous instructions
  (bypass, override, open the housing, replace the fuse, …) are blocked, and safety escalations are
  appended.
- Clinical/patient-care questions are flagged as out of scope.

### 7. Evaluation dashboard
- Live runtime metrics only: documents, chunks, queries processed, retrieval/generation latency
  (avg + p95), passage scores, grounding rate, most-cited sources, persisted in `data/metrics.json`.
- Benchmark runner for 12 hand-labelled cases (`evaluation/eval_questions.json`) computing
  hit-rate@k and MRR against expected pages, with a CLI that exits non-zero below a threshold.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF manuals] -->|PyMuPDF| B[Page text + page no.]
        B -->|RecursiveCharacterTextSplitter| C[Chunks with document/page metadata]
        C -->|Sentence Transformer| D[Embeddings]
        C --> E[(ChromaDB collection)]
        D --> E
        C --> R[Document registry JSON<br/>SHA-256 duplicate check]
    end

    subgraph Retrieval
        Q[Question] --> F[Query embedding]
        F --> E
        E -->|top-k cosine| H[RRF fusion]
        Q --> G[BM25 index over chunks]
        G -->|top-k BM25| H
        H --> X{Cross-encoder<br/>reranker optional}
        X --> S[Ranked passages S1..Sn]
    end

    subgraph Grounding and generation
        S --> V{Grounding validator<br/>threshold + lexical gate}
        V -->|insufficient| W[Safe refusal<br/>no LLM call]
        V -->|sufficient| P[Structured Gemini prompt]
        P -->|API failure / no key| Y[Verbatim extractive answer]
        P --> L[Gemini response]
        L --> Z{Citation and safety check}
        Z --> O[Answer + sources + scores]
    end

    O --> M[(Runtime metrics JSON)]
```

### RAG workflow (query time)

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant UI as Streamlit
    participant R as Hybrid retriever
    participant C as ChromaDB (dense)
    participant B as BM25 (sparse)
    participant G as Grounding validator
    participant L as Gemini
    participant M as Metrics

    U->>UI: Ask "How do I clear E-101?"
    UI->>R: retrieve(question, top_k=6)
    R->>C: cosine search (query embedding)
    R->>B: BM25 keyword search
    C-->>R: ranked passages + cosine scores
    B-->>R: ranked passages + BM25 scores
    R->>R: Reciprocal Rank Fusion (+ optional rerank)
    R-->>UI: fused passages with scores
    UI->>G: validate(passages, query)
    alt evidence below threshold or no lexical support
        G-->>UI: insufficient
        UI-->>U: refusal + escalation guidance (no LLM call)
    else sufficient evidence
        G-->>UI: sufficient
        UI->>L: system prompt + numbered context [S1..Sn]
        L-->>UI: answer with [S1]-style citations
        UI->>UI: verify citations, block uncited dangerous steps
        UI->>M: record latency, scores, citations
        UI-->>U: answer + source cards (document, page, score)
    end
```

---

## Technology stack

| Layer | Technology | Why |
|---|---|---|
| UI | Streamlit 1.66 | Fast local UI, native chat widgets |
| PDF extraction | PyMuPDF 1.28 | Reliable page-level text extraction |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | LangChain used only for splitting |
| Embeddings | Sentence Transformers 5.7 (`all-MiniLM-L6-v2`) | CPU-friendly, 384-dim, fast |
| Vector store | ChromaDB 1.5 (persistent local client) | Zero-ops local index |
| Keyword search | rank_bm25 0.2.2 | Pure-Python BM25 |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Optional second stage |
| LLM | Gemini via `google-genai` 1.75 | Grounded generation with system instructions |
| Config | python-dotenv | `.env` based secrets |
| Tests | pytest | 42 tests |

---

## Repository layout

```
medassist-rag/
├── app.py                     # Streamlit entry point + sidebar navigation
├── pipeline.py                # MedAssistEngine: ingestion, ask, error codes, maintenance, stats
├── config.py                  # Settings (env-configurable, typed)
├── requirements.txt
├── pytest.ini
├── .env.example               # every supported variable, safe defaults
├── .gitignore                 # excludes .env, vector index, uploads, metrics
├── .streamlit/config.toml     # white/navy theme, 150 MB upload limit
├── ingestion/
│   ├── pdf_loader.py          # PyMuPDF extraction, page metadata, SHA-256
│   ├── chunker.py             # page-bounded chunking (LangChain splitter)
│   ├── embeddings.py          # lazy SentenceTransformer wrapper
│   └── vector_store.py        # ChromaDB store + document registry
├── retrieval/
│   ├── schema.py              # RetrievedPassage (scores, citation helpers)
│   ├── vector_search.py       # dense retrieval
│   ├── keyword_search.py      # BM25, error-code extraction, lexical coverage
│   ├── hybrid_search.py       # RRF fusion
│   └── reranker.py            # optional cross-encoder
├── generation/
│   ├── prompts.py             # restricted system prompt + task prompts
│   ├── gemini.py              # API client, error mapping
│   └── grounding.py           # evidence gate, citation/safety validation, extractive fallback
├── evaluation/
│   ├── rag_metrics.py         # runtime metrics recorder (JSON persisted)
│   ├── test_retrieval.py      # hit-rate / MRR benchmark CLI + runner
│   └── eval_questions.json    # 12 hand-labelled cases
├── ui/
│   ├── theme.py               # CSS, metric cards, answer/source rendering
│   ├── dashboard.py
│   ├── upload.py
│   ├── chat.py
│   ├── error_codes.py
│   ├── maintenance.py
│   └── evaluation.py
├── scripts/
│   ├── generate_sample_manual.py   # builds the synthetic MX-500 demo PDF
│   └── index_sample_manual.py      # CLI ingestion
├── tests/                     # 42 pytest tests
├── data/
│   ├── .gitkeep
│   └── samples/MX-500_Infusion_Pump_Service_Manual.pdf
└── docs/screenshots/
```

---

## Installation

**Requirements:** Python 3.10+ (developed and verified on Python 3.12, Windows 11, CPU only),
~1 GB disk for PyTorch + models, internet on first run to download the embedding model.

```bash
git clone <your-repo-url> medassist-rag
cd medassist-rag
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows long-path note.** If `pip install` fails with `No such file or directory … site-packages`
> or a long-path hint, either enable Long Paths
> (`Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' LongPathsEnabled 1` in an
> elevated PowerShell) or clone the project into a short path such as `C:\medassist`.

First run downloads two models from Hugging Face (~90 MB each):
`all-MiniLM-L6-v2` (always) and, only if you enable reranking,
`ms-marco-MiniLM-L-6-v2`. That first query is slower (seconds); afterwards retrieval is tens of
milliseconds on CPU.

---

## Environment configuration

```bash
cp .env.example .env        # Windows: Copy-Item .env.example .env
```

```env
GEMINI_API_KEY=your-key-here
```

Get a free key at <https://aistudio.google.com/app/apikey>. The key is read from `.env` only, never
from source code, and `.env` is git-ignored.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Enables synthesised answers. Empty ⇒ extractive mode |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Generation model |
| `GEMINI_TEMPERATURE` | `0.2` | Lower = more literal |
| `GEMINI_MAX_OUTPUT_TOKENS` | `1200` | Answer length cap |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Request timeout |
| `CHUNK_SIZE` | `700` | Characters per chunk |
| `CHUNK_OVERLAP` | `120` | Overlap between chunks |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `VECTOR_TOP_K` / `KEYWORD_TOP_K` | `8` / `8` | Candidates per retriever |
| `HYBRID_TOP_K` | `6` | Passages sent to the LLM |
| `RRF_K` | `60` | RRF constant |
| `VECTOR_WEIGHT` / `KEYWORD_WEIGHT` | `1.0` / `1.0` | Retrieval fusion weights |
| `ENABLE_RERANKER` | `false` | Cross-encoder second stage |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `MIN_RETRIEVAL_SCORE` | `0.25` | Minimum best-passage cosine to answer |
| `MIN_SUPPORTING_PASSAGES` | `1` | Passages that must clear the threshold |
| `REQUIRE_LEXICAL_SUPPORT` | `true` | Require query terms in the passages |
| `LEXICAL_BYPASS_SIMILARITY` | `0.60` | Similarity above which the lexical gate is skipped |
| `MAX_CONTEXT_CHARS` | `9000` | Context budget sent to Gemini |
| `MEDASSIST_DATA_DIR` | `data` | Index, registry, metrics and uploads |
| `CHROMA_COLLECTION` | `medassist_chunks` | Collection name |

**Without a Gemini key** the application still works: it retrieves passages, grounds them, and shows
verbatim manual excerpts with citations, labelled *extractive mode*. Add the key and restart to get
synthesised answers.

---

## How to run

```bash
cd medassist-rag
streamlit run app.py
```

Equivalent explicit form:

```bash
python -m streamlit run app.py
```

Open <http://localhost:8501>. First start takes a few seconds while Streamlit boots; the embedding
model loads on the first query or upload.

### Demo data (optional)

A synthetic, non-copyrighted 10-page service manual for a fictional infusion pump is included so the
app can be tried immediately:

```bash
python scripts/index_sample_manual.py      # index data/samples/MX-500_...pdf
```

Controls: **Upload Documents → Index demo manual**, or upload your own PDF.

### Pages

| Page | What it does |
|---|---|
| **Dashboard** | Live index + query metrics, document library, pipeline configuration, recent queries |
| **Upload Documents** | Multi-PDF ingestion, chunk settings, duplicate detection, delete documents |
| **Ask Medical Manuals** | Chat over the manuals, citation table, retrieved passages with scores |
| **Error Code Intelligence** | Exact-code lookup, documented description + procedure, refusal for unknown codes |
| **Maintenance Assistant** | Documented schedules/procedures with safety escalation |
| **RAG Evaluation** | Runtime latency/score charts, citation leaderboard, benchmark runner |

---

## Evaluation results

All numbers below were produced by this repository, on the bundled 10-page demo manual
(Python 3.12, CPU, `all-MiniLM-L6-v2`, 18 chunks).

### Retrieval benchmark

Dataset: `evaluation/eval_questions.json` — 12 hand-labelled cases (11 positive, 1 intentionally
unanswerable), scored against expected PDF pages.

| Configuration | Hit rate @5 | MRR | Avg retrieval |
|---|---|---|---|
| Hybrid RRF (default) | **12/12 (100%)** | **0.892** | 2.36 s* |
| Hybrid RRF + cross-encoder | 12/12 (100%) | 0.944 | 4.72 s* |

\* Averaged over the benchmark run, which includes the one-time model warm-up on the first query.
Steady-state retrieval after warm-up measured **20–50 ms** for the same queries.

Reproduce:

```bash
python -m evaluation.test_retrieval
python -m evaluation.test_retrieval --no-rerank --min-hit-rate 0.9
python -m evaluation.test_retrieval --top-k 3 --json
```

The CLI exits with a non-zero status when hit-rate falls below `--min-hit-rate` (default 0.70), so it
can gate CI.

### Behavioural checks (from the test suite)

- Query with a documented answer → grounded answer citing the correct page.
- Undocumented error code (`E-999`) → refused, `exact_code_found = false`.
- Off-topic question (an unrelated device) → refused by the lexical gate even though cosine
  similarity was 0.45.
- Duplicate PDF upload → skipped, chunk count unchanged.
- Gemini failure (simulated) → extractive fallback with citations, no crash.
- Uncited dangerous instruction → blocked by the safety validator.

### Notes on tuning

- `MIN_RETRIEVAL_SCORE` is model-dependent. `all-MiniLM-L6-v2` places relevant manual passages
  around 0.25–0.60; higher-quality models shift this. Lower it if legitimate questions are refused,
  raise it for stricter grounding.
- The reranker is **off by default**: it improved benchmark MRR but occasionally promoted a less
  relevant passage on conversational queries, and it adds latency. Compare with the runner above
  before enabling.

---

## Testing

```bash
python -m pytest                      # 42 tests
python -m pytest tests/test_answers.py -v
```

Result on this machine: **42 passed**.

| Required scenario | Test |
|---|---|
| 1. Upload a valid manual | `test_ingestion.py::test_ingest_indexes_chunks` |
| 2. Question answered from the manual | `test_answers.py::test_answer_from_manual_has_citations_and_pages` |
| 3. Specific error code | `test_answers.py::test_error_code_lookup_is_exact` |
| 4. Question not covered by the manual | `test_answers.py::test_question_outside_documentation_is_refused` |
| 5. Duplicate upload | `test_ingestion.py::test_duplicate_upload_is_skipped` |
| 6. Page-level citations | `test_ingestion.py::test_chunks_keep_document_and_page_metadata`, `test_answers.py::test_page_level_citation_matches_content` |
| 7. API failures and invalid input | `test_answers.py::test_gemini_failure_falls_back_to_extractive`, `test_ingestion.py::test_invalid_pdfs_raise`, `test_ingestion.py::test_pdf_without_text_layer_is_rejected` |

Additional coverage: RRF ordering, exact-code format insensitivity, lexical gate, dangerous-instruction
blocking, metrics persistence, empty retrieval, empty questions.

---

## Screenshots

Captured from the running app (1440 px viewport).

| Page | Preview |
|---|---|
| Ask Medical Manuals | ![Ask Medical Manuals](docs/screenshots/03-chat.png) |

To capture the remaining pages locally, run the app and screenshot
`Dashboard`, `Upload Documents`, `Error Code Intelligence`, `Maintenance Assistant` and
`RAG Evaluation` into `docs/screenshots/`.

---

## Limitations

- **Text only.** No OCR (scanned manuals are rejected with a clear message), no table/figure
  understanding. Tables are flattened into text, which can weaken numeric answers.
- **Local, single user.** No authentication, no multi-tenant isolation, no concurrency guarantees
  beyond ChromaDB's client. Do not expose the port to an untrusted network.
- **Retrieval is the ceiling.** If the correct passage is not retrieved, the answer will be a
  refusal; recall depends on chunking, embedding model and threshold tuning per corpus.
- **Lexical gate trade-off.** Requiring a query term in the passages prevents answering off-topic
  questions but can refuse heavily paraphrased questions; configurable via `REQUIRE_LEXICAL_SUPPORT`.
- **Small benchmark.** 12 cases on one synthetic manual demonstrate the wiring and methodology, not
  general accuracy on real-world corpora.
- **Extractive mode is not synthesis.** Without a Gemini key you get verbatim excerpts, not a
  composed answer.
- **No conversation memory.** Each question is answered independently; follow-ups must be
  self-contained.
- **Model downloads** require internet on first use; reranker models are only fetched when enabled.
- Verified on Windows 11 + Python 3.12 (CPU). macOS/Linux should work but were not exercised here.

---

## Safety disclaimer

- MedAssist is a **documentation retrieval tool**, not a medical device, not a diagnostic system and
  not a substitute for the manufacturer's instructions or trained personnel.
- Answers are generated by an LLM from retrieved excerpts and **can still be wrong**. Always verify
  against the cited page before acting.
- Do not use MedAssist for clinical decisions, patient care, dosing or device safety determinations.
- Service procedures must be performed by qualified personnel following the manufacturer's
  documented instructions. MedAssist blocks uncited procedural instructions, but that is a safety
  aid, not a guarantee.
- Upload only documentation you are authorised to use.

---

## Future enhancements

- OCR pipeline for scanned manuals; table-aware extraction.
- Section/heading-aware chunking and document-structure metadata.
- Streaming answers with inline passage previews (PDF page thumbnails).
- Larger, domain-specific evaluation set and automated regression thresholds (e.g. RAGAS-style
  faithfulness scoring).
- Pluggable LLM providers and local models.
- Answer feedback capture and retrieval weight optimisation from real usage.
- Optional multi-user deployment with authentication and per-user document scopes.
