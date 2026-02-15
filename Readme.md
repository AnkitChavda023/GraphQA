# Graph-Based QA

Document question answering using graphs. The system reads a PDF (or a HotpotQA
context), builds three linked graphs from it, and answers questions by
retrieving and reasoning over those graphs. It ships with a Streamlit app for
interactive use and an evaluation pipeline that compares the graph approach
against LLM baselines on HotpotQA.

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [Project Structure](#project-structure)
3. [Requirements](#requirements)
4. [Setup](#setup)
5. [Run the Streamlit App](#run-the-streamlit-app)
6. [Run on the HotpotQA Dataset](#run-on-the-hotpotqa-dataset)
7. [Run the Evaluation Pipeline](#run-the-evaluation-pipeline)
8. [Configuration](#configuration)
9. [Results](#results)
10. [Troubleshooting](#troubleshooting)

---

## How It Works

The pipeline has three graph layers plus a reasoning stage:

| Layer | Module | What it does |
| ----- | ------ | ------------ |
| Document Reasoning Graph (DRG) | `parser/drg_nodes.py`, `parser/drg_graph.py` | Splits the document into sentence nodes and links similar sentences (embedding similarity threshold, default 0.75). |
| Span Graph | `parser/span_extractor.py`, `parser/span_graph.py` | Extracts finer phrase/clause spans and links them with discourse and semantic relations (threshold, default 0.70). |
| Knowledge Graph (KG) | `parser/knowledge_graph.py` | Extracts entity/relation triples with spaCy and supports entity lookup, shortest-path evidence and multi-hop expansion. |
| Reasoning | `parser/enhanced_reasoner.py`, `parser/advanced_retrieval.py` | Hybrid retrieval (BM25 + semantic embeddings), graph centrality, cross-encoder re-ranking, question decomposition. |
| Answer selection | `parser/answer_selector.py` | Extractive QA model picks the final answer span from the retrieved evidence. |

Flow:

```text
PDF -> pdf_parser -> sentences -> DRG + Span Graph + Knowledge Graph
Question -> question_processor -> hybrid retrieval over graphs -> evidence
Evidence -> answer_selector -> answer + supporting spans
```

Default embedding model: `BAAI/bge-large-en-v1.5`.
Default spaCy model for the KG: `en_core_web_trf`.

A longer write-up of every module is in
[docs/implementation_report.md](docs/implementation_report.md).

---

## Project Structure

```text
GraphQA/
├── app.py                      # Streamlit app: PDF upload and question answering
├── hotpot_dataset.py           # Run the graph QA pipeline on HotpotQA
├── setup_nltk.py               # Download NLTK data (stopwords, punkt)
├── requirements.txt            # Python dependencies
├── Readme.md
├── parser/                     # Core logic
│   ├── config.py               #   Env-based settings (embed model, OCR, tables)
│   ├── pdf_parser.py           #   PDF text / table / OCR extraction
│   ├── sentence_splitter.py    #   Sentence segmentation (spaCy + regex fallback)
│   ├── section_utils.py        #   Section header detection
│   ├── drg_nodes.py            #   Pages -> sentence nodes
│   ├── drg_graph.py            #   Document Reasoning Graph
│   ├── span_extractor.py       #   Span extraction
│   ├── span_graph.py           #   Span Graph
│   ├── knowledge_graph.py      #   Knowledge Graph (triples, analytics, queries)
│   ├── question_processor.py   #   Question typing and decomposition
│   ├── advanced_retrieval.py   #   BM25, centrality, hybrid scoring
│   ├── enhanced_reasoner.py    #   Main retrieval / reasoning orchestrator
│   ├── answer_selector.py      #   Final answer span selection
│   ├── comparison_utils.py     #   Yes/no and comparison question handling
│   ├── evaluator.py            #   EM / F1 metrics
│   └── model_cache.py          #   Shared model loading cache
├── evaluation/                 # Evaluation pipeline
│   ├── run_eval.py             #   Entry point
│   ├── config.py               #   Evaluation settings
│   ├── metrics.py              #   EM / F1 metrics
│   ├── results_table.py        #   Combined comparison table
│   ├── graph/                  #   Graph pipeline evaluation
│   └── llm/                    #   LLM baselines (Ollama): closed-book, open-book, naive RAG
├── docs/                       # Diagrams and implementation report
├── graphs/                     # Generated at runtime (graph files, images)
└── hotpot_train_v1.1.json      # HotpotQA dataset (download separately, git-ignored)
```

`graphs/` and `results/` are created at runtime. `hotpot_train_v1.1.json` is not included in
the repository.

---

## Requirements

- Python 3.14 (the coreference extension `coreferee` is only installed on
  Python below 3.13; the pipeline works without it)
- A few GB of free disk space for the models downloaded on first run
- Optional: a GPU (PyTorch will use CUDA automatically if available)
- Optional: [Ollama](https://ollama.com) with the `llama3` model, only for the
  LLM baselines
- Optional: Tesseract OCR, only if you enable OCR for scanned PDFs

Check your Python version:

```bash
python --version
```

---

## Setup

### 1. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLTK data (required)

```bash
python setup_nltk.py
```

### 4. Install the spaCy models

```bash
python -m spacy download en_core_web_trf
python -m spacy download en_core_web_sm
```

### 5. HotpotQA dataset (only for dataset / evaluation runs)

Download `hotpot_train_v1.1.json` from the
[HotpotQA website](https://hotpotqa.github.io/) and place it in the project
root.

---

## Run the Streamlit App

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

1. Upload a PDF.
2. Wait while the graphs are built from the document.
3. Ask a question.
4. View the answer, confidence and the supporting evidence spans.

If the `streamlit` command is not found:

```bash
python -m streamlit run app.py
```

(Use `python3` on Linux.)

---

## Run on the HotpotQA Dataset

```bash
python hotpot_dataset.py                       # default: 50 questions
python hotpot_dataset.py --num 100             # 100 questions
python hotpot_dataset.py --num 0               # all selected questions
python hotpot_dataset.py --level easy --num 50
python hotpot_dataset.py --level medium --num 50
python hotpot_dataset.py --level hard --num 50
```

Options:

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--dataset` | `hotpot_train_v1.1.json` | Path to the dataset file |
| `--num` | `50` | Number of questions (`0` = all) |
| `--seed` | `42` | Sampling seed |
| `--level` | `all` | `easy`, `medium`, `hard` or `all` |
| `--embed-model` | `BAAI/bge-large-en-v1.5` | Sentence embedding model |
| `--drg-threshold` | `0.75` | Similarity threshold for DRG edges |
| `--span-threshold` | `0.70` | Similarity threshold for span edges |
| `--kg-model` | `en_core_web_trf` | spaCy model (use `en_core_web_sm` for speed) |
| `--kg-hops` | `2` | Hops used when expanding the KG |

---

## Run the Evaluation Pipeline

All evaluation runs go through one entry point. Results are generated in a
`results/` folder.

```bash
# Graph pipeline only
python -m evaluation.run_eval --mode graph --num 6 --seed 42

# LLM baselines only (closed-book, open-book, naive RAG)
python -m evaluation.run_eval --mode llm --num 6 --seed 42

# Everything, then print a combined comparison table
python -m evaluation.run_eval --mode all --num 6 --seed 42
```

The same seed gives the same sampled questions for the graph and LLM runs, so
the comparison is fair.

To run just the LLM evaluator module:

```bash
python -m evaluation.llm.llm_eval --num 6 --seed 42
```

### LLM baselines need Ollama

```bash
ollama pull llama3
ollama serve
```

The default endpoint is `http://localhost:11434`.

### Output files

| File | Content |
| ---- | ------- |
| `results/graph_eval_results.json` / `.txt` / `graph_eval_log.txt` | Graph pipeline results and log |
| `results/llm_eval_results.json` / `.txt` / `llm_eval_log.txt` | Closed-book and open-book LLM results and log |
| `results/naive_rag_eval_results.json` / `.txt` / `naive_rag_eval_log.txt` | Naive RAG results and log |
| `results/combined_analysis.json` / `.txt` | Combined comparison of all methods |

---

## Configuration

### Evaluation settings: `evaluation/config.py`

| Setting | Default | Meaning |
| ------- | ------- | ------- |
| `NUM_QUESTIONS` | `1` | Questions to evaluate, split across easy/medium/hard (`0` = full dataset) |
| `SEED` | `42` | Sampling seed |
| `RUN_MODE` | `"graph"` | `"graph"`, `"llm"` or `"all"` |
| `HOTPOT_PATH` | `hotpot_train_v1.1.json` | Dataset path |
| `EMBED_MODEL` | `BAAI/bge-large-en-v1.5` | Embedding model |
| `DRG_THRESHOLD` / `SPAN_THRESHOLD` | `0.75` / `0.70` | Graph edge thresholds |
| `KG_MODEL` / `KG_HOPS` | `en_core_web_trf` / `2` | Knowledge graph settings |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3` | LLM backend |
| `NAIVE_RAG_TOP_K` | `5` | Sentences given to the LLM in naive RAG |
| `RESULTS_DIR` | `results` | Output folder |

Command-line flags (`--mode`, `--num`, `--seed`) override these.

### Environment variables: `parser/config.py`

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `BEST_RESPONSE_EMBED_MODEL` | `BAAI/bge-large-en-v1.5` | Default embedding model for everything |
| `UI_EMBED_MODEL` | same as above | Embedding model for the app |
| `BATCH_EMBED_MODEL` | same as above | Embedding model for batch runs |
| `HOTPOT_EMBED_MODEL` | same as above | Embedding model for HotpotQA runs |
| `PDF_ENABLE_OCR` | `false` | Enable OCR for scanned PDFs (needs Tesseract) |
| `PDF_ENABLE_TABLES` | `true` | Extract tables with pdfplumber |
| `PDF_OUTPUT_DIR` | `.` | Output directory for extracted assets |

Example (Windows PowerShell):

```powershell
$env:PDF_ENABLE_OCR = "true"
streamlit run app.py
```

---

## Results

HotpotQA with the Knowledge Graph (500 questions):

| Metric | Value |
| ------ | ----- |
| Questions evaluated | 500 |
| Answered | 500 (100.0%) |
| Exact Match (EM) | 0.3700 (37.0%) |
| F1 Score | 0.4817 (48.2%) |
| EM bridge / comparison | 0.4257 / 0.3147 |
| F1 bridge / comparison | 0.5139 / 0.4498 |
| Avg reasoning depth | 6.10 |
| Avg KG nodes / edges | 72 / 56 |
| Avg time per question | 54.52 s |
| Total pipeline time | 463.7 min (27820 s) |

Diagrams are in `docs/`:

- Flow diagram: `docs/flow_diagram.svg`
- Architecture diagram: `docs/architecture_diagram.pdf`
- Flowchart sources: `docs/codebase_flowchart.mmd`, `docs/codebase_flowchart_concise.puml`

Graph images (`graphs/drg_graph.png`, `graphs/span_graph.png`) are generated
when the pipeline runs.

---

## Troubleshooting

- **`streamlit` not found:** run `python -m streamlit run app.py`.
- **NLTK errors about stopwords or punkt:** run `python setup_nltk.py` again.
- **spaCy model not found:** run the two `python -m spacy download ...` commands
  from the setup section.
- **Slow runs:** use `--kg-model en_core_web_sm`, fewer questions, or a GPU. The
  first run also downloads the embedding and QA models.
- **`hotpot_train_v1.1.json` not found:** download it and put it in the project
  root, or pass `--dataset <path>`.
- **LLM evaluation fails to connect:** make sure Ollama is running and the
  `llama3` model is pulled.
- **Scanned PDFs return no text:** install Tesseract and set `PDF_ENABLE_OCR=true`.
