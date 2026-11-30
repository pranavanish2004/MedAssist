# MedAssist

**Grounded, citation-first RAG assistant for medical device service manuals.**

MedAssist lets biomedical engineers and technicians upload manufacturer PDF manuals and ask
questions about device operation, alarms, troubleshooting, preventive maintenance, specifications
and safety instructions. Every answer is retrieved from the indexed documentation and carries
document + page citations. When the manuals do not contain the answer, MedAssist refuses instead
of guessing.

### 🔗 Live demo: **[medassist-rag.streamlit.app](https://medassist-rag.streamlit.app/)**

The hosted demo runs on a bundled synthetic MX-500 infusion-pump manual (indexed automatically on
start). Try *"What does error code E-101 mean?"*, then *"How do I clear it?"*, or a question the
manual does not cover. The evaluation numbers below also include a real 286-page Philips IntelliVue
MP5 service manual, which is not published here for copyright reasons.

[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://medassist-rag.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-0B2545)
![Streamlit](https://img.shields.io/badge/Streamlit-1.66-0B2545)
![ChromaDB](https://img.shields.io/badge/Vector%20store-ChromaDB-1B4965)
![Tests](https://img.shields.io/badge/tests-pytest-0F7B4F)

> MedAssist is a **technical documentation assistant**, not a medical diagnosis system. It does not
> provide clinical or patient-care advice. See [Safety disclaimer](#safety-disclaimer).

---

## Overview

| | |
|---|---|
| **Product** | MedAssist — medical device documentation intelligence |
| **Skill demonstrated** | Hybrid RAG (dense + BM25 + RRF), grounding validation, source attribution, multi-turn query rewriting, device scoping, LLM integration, end-to-end evaluation |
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

### 7. Multi-turn chat (follow-up questions)
- "What does E-101 mean?" followed by "How do I clear it?" works: follow-ups are rewritten into a
  standalone question ("How do I clear error code E-101?") before retrieval.
- With Gemini, the rewrite is a separate, temperature-0 call that is told to resolve references only
  and never answer or add facts; the output is rejected if it looks like an answer.
- Without Gemini (or if the rewrite fails) a deterministic fallback carries the previous question's
  device names and codes into the search. Standalone questions skip the step entirely.
- The chat shows how a follow-up was interpreted, so a wrong reading is visible.

### 8. Multi-manual device scoping
- A **Search in** selector (chat, maintenance, error codes) restricts retrieval to one manual; the
  filter is applied inside ChromaDB (`where` on `doc_id`) and inside every BM25/coverage/phrase list.
- **Automatic scoping**: if the question names a model number or code (`MX-500`, `E-101`) that only
  one indexed manual mentions, only that manual is searched. This removes the "right topic, wrong
  device" failure where a temperature question about one pump is answered from another device's
  specification page. Disable with `AUTO_SCOPE_DOCUMENTS=false`.
- Documents can be given readable display names (Upload → *Rename a document*), used in citations
  and selectors without re-indexing.

### 9. Evaluation
- Live runtime metrics only: documents, chunks, queries processed, retrieval/generation latency
  (avg + p95), passage scores, grounding rate, most-cited sources, persisted in `data/metrics.json`.
- **Retrieval benchmark**: 45 hand-labelled cases over two manuals, hit-rate@k (recall@k) and MRR
  against expected pages; the CLI exits non-zero below a threshold.
- **Answer benchmark** (`evaluation/answer_eval.py`): runs the same cases through the full pipeline
  and scores what the user sees — citation precision (cited pages that are expected pages),
  citation hit rate, refusal accuracy on unanswerable questions, answer rate, end-to-end latency,
  and optionally an LLM-judged **faithfulness** score (share of cited claims supported by the cited
  passage). Benchmark runs never pollute the runtime metrics.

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
| Tests | pytest | Unit, integration and benchmark tests |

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
├── .gitignore                 # excludes .env, secrets, vector index, uploads, metrics
├── .streamlit/config.toml     # white/navy theme, 150 MB upload limit
├── .streamlit/secrets.toml.example  # Streamlit Cloud secrets template
├── ingestion/
│   ├── pdf_loader.py          # PyMuPDF extraction, page metadata, SHA-256
│   ├── chunker.py             # page-bounded chunking (LangChain splitter)
│   ├── embeddings.py          # lazy SentenceTransformer wrapper
│   └── vector_store.py        # ChromaDB store + document registry
├── retrieval/
│   ├── schema.py              # RetrievedPassage (scores, citation helpers)
│   ├── vector_search.py       # dense retrieval
│   ├── keyword_search.py      # BM25, coverage, phrases, error codes, document filters
│   ├── query_analysis.py      # identifiers, alarm labels, intents, evidence signals
│   ├── hybrid_search.py       # multi-scale RRF fusion, device scoping, diagnostics
│   └── reranker.py            # optional cross-encoder
├── generation/
│   ├── prompts.py             # restricted system prompt + task prompts
│   ├── gemini.py              # API client, retries, error mapping
│   ├── followup.py            # follow-up question rewriting (Gemini + deterministic fallback)
│   └── grounding.py           # evidence gate, citation/safety validation, extractive fallback
├── evaluation/
│   ├── rag_metrics.py         # runtime metrics recorder (JSON persisted)
│   ├── test_retrieval.py      # hit-rate / MRR benchmark CLI + runner
│   ├── answer_eval.py         # end-to-end citation / refusal / faithfulness benchmark
│   ├── eval_questions.json    # 12 hand-labelled cases (demo manual)
│   └── eval_mp5_questions.json # 33 hand-labelled cases (Philips IntelliVue MP5 manual)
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
│   ├── index_sample_manual.py      # CLI ingestion (generates the demo PDF if missing)
│   ├── retrieval_audit.py          # before/after + fusion ablation over both datasets
│   └── retrieval_diagnostics.py    # per-list rankings and gate signals for one question
├── tests/                     # pytest suite (ingestion, retrieval, grounding, follow-ups, scoping, evals)
├── data/
│   ├── .gitkeep
│   └── samples/               # demo PDF, generated on demand (git-ignored)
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
| `GEMINI_MODEL` | `gemini-3.5-flash` | Generation model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Tried once when the main model is overloaded (503), rate-limited or times out; empty disables |
| `GEMINI_TEMPERATURE` | `0.2` | Lower = more literal |
| `GEMINI_MAX_OUTPUT_TOKENS` | `1200` | Answer length cap |
| `GEMINI_TIMEOUT_SECONDS` | `45` | Per-request timeout (the follow-up rewrite uses 20 s) |
| `GEMINI_MAX_ATTEMPTS` | `3` | Attempts for rate-limit/5xx/timeout failures |
| `GEMINI_RETRY_BASE_DELAY` / `GEMINI_RETRY_MAX_DELAY` | `1.5` / `12` | Exponential backoff bounds (seconds) |
| `GEMINI_TOTAL_TIMEOUT_SECONDS` | `240` | Overall retry budget per question |
| `CHUNK_SIZE` | `700` | Characters per chunk |
| `CHUNK_OVERLAP` | `120` | Overlap between chunks |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `VECTOR_TOP_K` / `KEYWORD_TOP_K` | `20` / `20` | Candidates per retriever (the audit machine used `8`) |
| `HYBRID_TOP_K` | `6` | Passages sent to the LLM |
| `FUSION_STRATEGY` | `multi_scale_rrf` | `multi_scale_rrf` \| `rrf` \| `score` |
| `RRF_K` | `60` | RRF constant (second scale is fixed at k=1) |
| `BEST_RANK_WEIGHT` | `0.3` | Weight of the k=1 scale |
| `VECTOR_WEIGHT` / `KEYWORD_WEIGHT` | `1.0` / `1.0` | Retrieval fusion weights |
| `COVERAGE_WEIGHT` | `1.2` | IDF-weighted coverage list (finds terse table rows) |
| `EXPANSION_WEIGHT` | `0.7` | Intent-expanded BM25 list |
| `PHRASE_WEIGHT` | `1.0` | Adjacent-term phrase list |
| `IDENTIFIER_BOOST` | `0.6` | Re-rank boost for a selective model/part number |
| `MAX_CHUNKS_PER_PAGE` | `2` | Page diversification cap |
| `CONTEXT_NEIGHBOUR_CHUNKS` | `1` | Neighbour chunks added around each hit |
| `AUTO_SCOPE_DOCUMENTS` | `true` | Search only the manual that mentions a named model/code |
| `ENABLE_FOLLOWUP_REWRITE` | `true` | Rewrite follow-up questions using the chat history |
| `FOLLOWUP_HISTORY_TURNS` | `3` | Previous turns considered for a rewrite |
| `AUTO_INDEX_DEMO` | `true` | Index the demo manual on first start if the knowledge base is empty |
| `REQUIRE_KNOWN_IDENTIFIERS` | `true` | Refuse when a named device/code is absent from the evidence |
| `REQUIRE_DISTINCTIVE_TERM` | `true` | Refuse when only generic words matched |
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

A synthetic, non-copyrighted 10-page service manual for a fictional infusion pump is generated and
indexed automatically on first start when the knowledge base is empty (`AUTO_INDEX_DEMO=true`), so
the app — including a fresh deployment — can be tried immediately. To do it manually:

```bash
python scripts/index_sample_manual.py      # generates (if needed) and indexes the demo PDF
```

Controls: **Upload Documents → Index demo manual**, or upload your own PDF.

### Pages

| Page | What it does |
|---|---|
| **Dashboard** | Live index + query metrics, document library, pipeline configuration, recent queries |
| **Upload Documents** | Multi-PDF ingestion, chunk settings, duplicate detection, document renaming (deletion is on the Dashboard) |
| **Ask Medical Manuals** | Multi-turn chat with follow-up rewriting, per-manual scoping, citation table, passages with scores |
| **Error Code Intelligence** | Exact-code lookup scoped to a manual, documented description + procedure, refusal for unknown codes |
| **Maintenance Assistant** | Documented schedules/procedures with safety escalation, per-manual scoping |
| **RAG Evaluation** | Runtime latency/score charts, citation leaderboard, retrieval benchmark, answer-quality benchmark |

---

## Evaluation results

All numbers below were produced by this repository (Python 3.12, CPU, `all-MiniLM-L6-v2`) on the
bundled 10-page demo manual (18 chunks) and the 286-page Philips IntelliVue MP5 service manual
(705 chunks).

### Retrieval benchmark

Two datasets, scored against expected PDF pages:

- `evaluation/eval_questions.json` — 12 hand-labelled cases on the bundled 10-page demo manual
  (11 positive, 1 intentionally unanswerable).
- `evaluation/eval_mp5_questions.json` — 33 hand-labelled cases on the 286-page Philips IntelliVue
  MP5 service manual across 11 categories (functionality, specifications, error codes, alarms,
  speaker/hardware troubleshooting, battery, ECG, preventive maintenance, tables, paraphrases,
  unsupported).

Combined: 41 positive + 4 unanswerable cases.

| Configuration | Hit@5 | MRR@5 | Unanswerable rejected | Wrong-manual top-1 |
|---|---|---|---|---|
| Baseline (vector + BM25 top-8, plain RRF, similarity gate) | 88% | 0.676 | 0% | 5% |
| RRF over the five lists, coverage 0.8 | 88% | 0.733 | 100% | 5% |
| RRF, coverage 1.2 / 1.5 / 2.0 | 88 / 88 / 88% | 0.733 / 0.728 / 0.729 | 100% | 5 / 5 / 7% |
| Normalised-score fusion | 90% | 0.779 | 100% | 0% |
| **Multi-scale RRF (k=60 + k=1, λ=0.3), coverage 1.2** | **95%** | **0.788** | **100%** | 7% |

These rows were measured before automatic device scoping was added. The current default adds
scoping on top of multi-scale RRF; `python -m scripts.retrieval_audit` prints it as `improved`
next to `improved_no_scope`, which isolates the effect of scoping on the wrong-manual rate.

Per dataset (baseline → default): MP5 hit@5 90% → **97%**, MRR 0.640 → **0.787**; demo manual
82% → **91%**, MRR 0.773 → **0.791**.

Warm retrieval latency (90 queries, CPU, `all-MiniLM-L6-v2`): **avg 91 ms · p50 85 ms · p95
135 ms**. The baseline was ~120 ms average with a similar tail; the extra ranked lists cost
little because BM25, coverage and phrase scoring all reuse one in-memory index.

#### Why multi-scale RRF

Plain RRF at k=60 rewards chunks that appear in several lists at modest ranks and can bury a
chunk that a single retriever ranks first — typically a one-row table entry or an exact alarm
label. Adding the k=1 scale keeps that top-of-list evidence competitive without discarding the
consensus signal. Normalised-score fusion scores better on MRR for the small demo manual but
loses recall on the 286-page manual, because cosine and BM25 scores are not calibrated against
each other. Set `FUSION_STRATEGY=score` (or `rrf`) to compare.

Reproduce:

```bash
python -m scripts.retrieval_audit                 # baseline + every fusion/weight profile
python -m scripts.retrieval_audit --profile improved --failures
python -m scripts.retrieval_audit --latency
python -m scripts.retrieval_diagnostics --answer "What does SPEAKER MALFUNCTION mean?"
python -m evaluation.test_retrieval --dataset evaluation/eval_mp5_questions.json --no-rerank
```

`scripts.retrieval_diagnostics` prints each ranked list (vector, BM25, intent-expanded BM25,
IDF-coverage, phrases), the fused ranking, the query plan and the evidence signals the grounding
gate sees, so a bad answer can be attributed to ingestion, ranking or gating.

The CLI exits with a non-zero status when hit-rate falls below `--min-hit-rate` (default 0.70), so it
can gate CI.

### Answer benchmark (end to end)

The retrieval benchmark checks that the right page is *retrieved*; the answer benchmark checks
what the user is actually shown. Each case goes through `engine.ask` — retrieval, grounding gate,
Gemini, citation validation — and the cited `[S#]` passages are compared with the expected pages.

```bash
python -m evaluation.answer_eval                                          # demo manual
python -m evaluation.answer_eval --dataset evaluation/eval_questions.json \
       --dataset evaluation/eval_mp5_questions.json --judge --delay 4 --json report.json
```

| Metric | Definition |
|---|---|
| Citation precision | cited passages on an expected page ÷ all cited passages |
| Citation hit rate | answered questions with at least one citation on an expected page |
| Refusal accuracy | unanswerable questions that were refused |
| Answer rate | answerable questions that were answered (not refused) |
| Faithfulness (`--judge`) | cited claims a Gemini judge finds supported by the cited passage |

**Latest run (30 Nov 2026, both manuals, 45 cases).** Gemini was overloaded and then hit the
free-tier daily quota during the run, so every answer fell back to extractive mode; these numbers
therefore describe retrieval + grounding, not Gemini's citation behaviour:

| Answer rate | Refusal accuracy | Citation hit rate | Citation precision (extractive, top-3) |
|---|---|---|---|
| 97.6% (40/41) | 100% (4/4) | 90% | 35% |

Re-run with `--judge` on a day with Gemini quota to measure model citation precision and
faithfulness.

The **RAG Evaluation** page's retrieval benchmark on both datasets with automatic device scoping
(top-5): **hit rate 96% (43/45), MRR 0.81**, warm retrieval ≈40 ms.

`--delay` spaces requests to stay under free-tier Gemini rate limits. Without a key the pipeline
runs in extractive mode (always cites the top three passages), so citation precision then measures
retrieval precision rather than the model's citation behaviour. The same benchmark runs from the
**RAG Evaluation** page.

### Behavioural checks (from the test suite)

- Query with a documented answer → grounded answer citing the correct page.
- Undocumented error code (`E-999`) → refused, `exact_code_found = false`.
- Off-topic question (an unrelated device) → refused by the lexical gate even though cosine
  similarity was 0.45.
- Duplicate PDF upload → skipped, chunk count unchanged.
- Gemini failure (simulated) → extractive fallback with citations, no crash.
- Uncited dangerous instruction → blocked by the safety validator.
- "How do I clear it?" after an E-101 question → rewritten to include E-101, answered from the
  alarm pages.
- Two manuals indexed, question names one model → only that manual is searched; an explicit
  manual selection never returns passages from another manual.

### Notes on tuning

- `MIN_RETRIEVAL_SCORE` is model-dependent. `all-MiniLM-L6-v2` places relevant manual passages
  around 0.25–0.60; higher-quality models shift this. Lower it if legitimate questions are refused,
  raise it for stricter grounding.
- `COVERAGE_WEIGHT` controls the IDF-weighted coverage list, which is what finds short table rows
  and terse specification lines that BM25 length-normalisation buries. `BEST_RANK_WEIGHT` controls
  how much a single retriever's #1 hit is trusted; `0.3` measured best across both manuals.
- `IDENTIFIER_BOOST` only applies to *selective* model/part numbers (rare in the corpus and
  containing a digit). Manufacturer and product-family names are ignored on purpose: boosting
  every page that mentions "Philips" just drowns the page that holds the answer.
- `REQUIRE_KNOWN_IDENTIFIERS` / `REQUIRE_DISTINCTIVE_TERM` are the evidence-based refusals. They
  do not lower any similarity threshold: a question naming a device or code that appears nowhere
  in the evidence, or matched only on generic words such as "monitor", is refused.
- The reranker is **off by default**: it improved benchmark MRR but occasionally promoted a less
  relevant passage on conversational queries, and it adds latency. Compare with the runner above
  before enabling.

---

## Testing

```bash
python -m pytest                      # full suite
python -m pytest tests/test_answers.py -v
```

`RUN_FULL_TEST.ps1` (Windows) runs the whole suite plus an app smoke test, the retrieval audit and
the answer benchmark, and writes everything to `test_results.txt`.

| Required scenario | Test |
|---|---|
| 1. Upload a valid manual | `test_ingestion.py::test_ingest_indexes_chunks` |
| 2. Question answered from the manual | `test_answers.py::test_answer_from_manual_has_citations_and_pages` |
| 3. Specific error code | `test_answers.py::test_error_code_lookup_is_exact` |
| 4. Question not covered by the manual | `test_answers.py::test_question_outside_documentation_is_refused` |
| 5. Duplicate upload | `test_ingestion.py::test_duplicate_upload_is_skipped` |
| 6. Page-level citations | `test_ingestion.py::test_chunks_keep_document_and_page_metadata`, `test_answers.py::test_page_level_citation_matches_content` |
| 7. API failures and invalid input | `test_answers.py::test_gemini_failure_falls_back_to_extractive`, `test_ingestion.py::test_invalid_pdfs_raise`, `test_ingestion.py::test_pdf_without_text_layer_is_rejected` |
| 8. Follow-up questions | `test_followup.py` (rewrite, fallback, standalone pass-through, engine follow-up) |
| 9. Multiple manuals | `test_scoping.py` (explicit scope, automatic scope, error-code scope, renaming) |
| 10. Answer benchmark | `test_answer_eval.py` (citation/refusal scoring, metrics isolation) |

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

- **Text only.** No OCR (scanned manuals are rejected with a clear message), no figure
  understanding. Detected tables are rendered one row per line with the column headings repeated
  (see `ingestion/pdf_loader.py`), which keeps rows attached to their labels, but a drawing or a
  scanned table is still invisible.
- **Unnamed questions across manuals.** When several manuals are indexed and the question names
  no device, the rank-1 chunk can come from the other manual (temperature, battery and alarm topics
  exist in most device manuals). Pick the manual in **Search in**, or name the model: a model
  number that only one manual mentions scopes the search to it automatically.
- **Terse specification pages.** A page whose spec list is split into a full chunk and a short
  repeated-footer chunk can lose one slot in the top 5 to the duplicate. The right page is
  retrieved; the specific line may be the sixth chunk.
- **Local, single user.** No authentication, no multi-tenant isolation, no concurrency guarantees
  beyond ChromaDB's client. Do not expose the port to an untrusted network.
- **Retrieval is the ceiling.** If the correct passage is not retrieved, the answer will be a
  refusal; recall depends on chunking, embedding model and threshold tuning per corpus.
- **Lexical gate trade-off.** Requiring a query term in the passages prevents answering off-topic
  questions but can refuse heavily paraphrased questions; configurable via `REQUIRE_LEXICAL_SUPPORT`.
- **Benchmark size.** 45 cases (41 positive, 4 unanswerable) over two manuals demonstrate the
  wiring and methodology; they are not a substitute for validation on your own corpus.
- **Extractive mode is not synthesis.** Without a Gemini key you get verbatim excerpts, not a
  composed answer.
- **Short conversation memory.** Follow-ups are resolved from the last few turns
  (`FOLLOWUP_HISTORY_TURNS`). Without Gemini the fallback only carries the previous question's
  vocabulary, so long chains of vague follow-ups ("and that one?") work best with a key.
- **Model downloads** require internet on first use; reranker models are only fetched when enabled.
- Verified on Windows 11 + Python 3.12 (CPU). macOS/Linux should work but were not exercised here.

---

## Deployment

The app runs unchanged on **Streamlit Community Cloud** (free):

1. Push the repository to GitHub. `.env`, `data/chroma/`, `data/documents.json` and
   `data/metrics.json` are git-ignored, so no key or local index is uploaded — check with
   `git status` before pushing.
2. On <https://share.streamlit.io> → **Create app** → pick the repo, branch and `app.py`; under
   **Advanced settings** choose Python 3.12.
3. In **Secrets**, paste the contents of `.streamlit/secrets.toml.example` with your real key. The
   app copies Streamlit secrets into environment variables at start-up, so `config.py` needs no
   changes.
4. Deploy. On first start the empty knowledge base indexes the demo manual automatically.

Notes: the first boot downloads `all-MiniLM-L6-v2` (~90 MB). Streamlit Cloud storage is
ephemeral, so manuals uploaded there disappear when the app restarts — upload your manuals after
each restart, or keep the hosted app as a demo on the bundled manual. Upload only documentation you
are allowed to share publicly.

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

- OCR pipeline for scanned manuals.
- Section/heading-aware chunking and document-structure metadata.
- Streaming answers with inline passage previews (PDF page thumbnails).
- Larger, domain-specific evaluation set and automated regression thresholds (e.g. RAGAS-style
  faithfulness scoring).
- Pluggable LLM providers and local models.
- Answer feedback capture and retrieval weight optimisation from real usage.
- Optional multi-user deployment with authentication and per-user document scopes.
