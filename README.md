# Enterprise Content Intelligence using RAG

It processes a provided 12-document enterprise corpus and evaluates retrieval, question answering, metadata analytics, access controls, and evidence-grounded responses.

The production-scale design (Part B) is in [ARCHITECTURE.md](ARCHITECTURE.md).

## What is implemented

- **Ingestion and retrieval:** Docling parsing, structure-aware chunking, BGE-small embeddings, LanceDB dense/BM25 hybrid search, reciprocal-rank fusion (RRF), and cross-encoder reranking.
- **Access and query execution:** Role-based ACL prefiltering, LLM query planning, cross-document multi-hop retrieval, and deterministic metadata analytics.
- **Response and diagnostics:** Chunk-cited answers, selective abstention, LLM-based claim checking, JSON traces, and OCR-quality escalation records.
- **Evaluation:** Recall@10, MRR@10, claim entailment rate, DeepEval rubric scores for abstention and conflict handling, ACL retrieval checks, and p50/p95 latency.


## 1. Get the repository

On Windows PowerShell (or an equivalent terminal), clone the submitted repository and enter its root directory:

```powershell
git clone https://github.com/OWNER/REPO.git enterprise-rag
cd enterprise-rag
```

**Run all commands below from the repository root** (the directory containing `eval.py` and `sample_dataset/`).

## 2. Prerequisites and installation

- Python **3.12**
- A valid **OpenAI API key**

Create a virtual environment and install the dependencies used by the PoC:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install openai python-dotenv pydantic docling docling-core sentence-transformers lancedb numpy tiktoken scikit-learn ir-measures deepeval
```

Configure the API key:

```powershell
$env:OPENAI_API_KEY = "YOUR_OPENAI_API_KEY"
```

The application uses `gpt-5-mini` for LLM calls, `BAAI/bge-small-en-v1.5` for embeddings, and `cross-encoder/ms-marco-MiniLM-L6-v2` for reranking.


## 3. Prepared dataset and indexes

| Path | Purpose |
|---|---|
| `sample_dataset/documents/` | All 12 supplied source documents |
| `sample_dataset/triage_metadata.json` | Document metadata, roles, quality/triage data |
| `sample_dataset/eval_queries.json` | The 12 evaluation queries and benchmark labels |
| `outputs/lancedb/` | Prepared LanceDB table and index files |
| `outputs/embeddings.npy` | Precomputed embedding vectors |
| `outputs/embedding_ids.json` | Embedding-to-chunk ID mapping |
| `outputs/chunks.jsonl` | Prepared source chunks |
| `outputs/parsed/` | Parsed document representations |


## 4. Execute the benchmark

From the project root, run:

```powershell
python eval.py
```

**Intended single-command flow:**

1. `eval.py` invokes `pipeline.py`.
2. `pipeline.py` executes **all 12** questions from `sample_dataset/eval_queries.json` through the RAG pipeline and writes fresh per-query JSON traces.
3. `eval.py` evaluates those traces and writes `outputs/evaluation_report.json`.

Expected output locations:

```text
outputs/
  traces/
    Q-01.json
    ...
    Q-12.json
  evaluation_report.json
```

The evaluation uses the configured OpenAI API key and can incur model API costs. Results may vary between runs because generation, planning, and LLM-based evaluation are nondeterministic.

## 5. Latest recorded evaluation

The latest shared 12-query report (a previously measured run, **not** a fresh-clone validation) contained:

| Metric | Observed result |
|---|---:|
| Document-level Recall@10 | 1.0000 |
| Document-level MRR@10 | 0.7143 |
| LLM-judged claim entailment rate | 0.9286 |
| DeepEval abstention appropriateness, mean score | 0.9975 |
| DeepEval contradiction handling, mean score | 0.9921 |
| Unauthorized documents found in recorded retrieval results | 0 |
| End-to-end p50 latency | 28.71 s |
| End-to-end p95 latency | 55.34 s |

**Interpretation:** DeepEval scores are LLM-judged rubric scores, not ground-truth accuracy. These 12-query latency measurements are not production SLAs. `eval.py` derives Recall@10/MRR@10 from document-level ranking and labeled relevant document IDs.

## 6. Submission artifacts and limitations

The assessment specifies a source repository with reproducible setup, **`ARCHITECTURE.md`**, **`eval.py`** and its evaluation report, and representative query traces demonstrating ACL denial, prompt-injection resistance, contradiction handling, and folder aggregation.

Known Part A gaps are near-duplicate/version clustering, arbitrary nested boolean prefiltering, clearance-based masking and citation granularity.
