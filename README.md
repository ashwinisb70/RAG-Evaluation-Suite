# RAG Evaluation Suite

A reproducible Python evaluation suite for a retrieval-augmented generation (RAG)
pipeline over `data/thinkpython2.pdf`. The project includes a grounded 31-question
dataset, PDF extraction, chunking, semantic embeddings, LangChain/Chroma retrieval,
context-grounded generation, deterministic retrieval/generation metrics, reports,
and pytest tests.

## Project overview

- 30 questions are answerable and grounded in the actual PDF.
- 1 question is deliberately unanswerable and is used as a negative-control case.
- Retrieval metrics and generation metrics are reported separately.
- The benchmark does not claim semantic correctness from a single lexical score.
- The actual benchmark is deterministic and makes no live API calls.

## Architecture

- `src/pdf_processor.py`: extracts PDF text with physical PDF page metadata.
- `src/chunking.py`: creates overlapping document chunks.
- `src/retrieval.py`: builds a LangChain Chroma vector store using
  `sentence-transformers/all-MiniLM-L6-v2` and cosine similarity retrieval.
- `src/generation.py`: provides deterministic, Ollama, and Groq answer providers.
- `src/rag_pipeline.py`: retrieves context, generates an answer, and adds citations.
- `src/evaluation.py`: computes retrieval and generation metrics.
- `src/evaluation_runner.py`: runs all dataset questions and writes reports.
- `src/reporting.py`: writes CSV, JSON, and Markdown reports.
- `src/dataset.py`: validates dataset shape and references against the PDF.
- `data/evaluation_dataset.json`: 31 question/answer records.
- `reports/`: actual generated evaluation artifacts.

## Installation

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The PDF source is expected at `data/thinkpython2.pdf`.

## Configuration

Copy `.env.example` to `.env` if desired. `.env` is ignored by Git.

The default provider is deterministic and requires no API key:

```text
RAG_GENERATION_PROVIDER=deterministic
```

For a local Ollama provider:

```text
RAG_GENERATION_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

For Groq:

```text
RAG_GENERATION_PROVIDER=groq
GROQ_API_KEY=your-local-secret
GROQ_MODEL=llama-3.1-8b-instant
```

Never commit `.env` or API keys.

## Run evaluation

Run the complete benchmark:

```powershell
python -m src.evaluation_runner --provider deterministic --top-k 5
```

Optional providers:

```powershell
python -m src.evaluation_runner --provider ollama --top-k 5
python -m src.evaluation_runner --provider groq --top-k 5
```

Outputs:

- `reports/evaluation_results.csv`: one row per question.
- `reports/evaluation_results.json`: individual question results with passages,
  citations, generated answers, and metrics.
- `reports/evaluation_summary.md`: dataset counts, metric tables, interpretation,
  methodology, limitations, and actual measured results.

## Metrics

Retrieval metrics use source/page relevance:

- Precision@K: relevant retrieved chunks divided by K.
- Recall@K: unique relevant pages retrieved divided by all relevant pages.
- MRR: reciprocal rank of the first relevant retrieved chunk.
- Hit Rate@K: whether at least one relevant page is in the top K.

Generation metrics are deterministic lexical metrics:

- Answer correctness: token-level F1 against the reference answer.
- Answer relevance: overlap between answer and question content.
- Faithfulness: overlap between answer and retrieved context.
- Unanswerable handling: whether the answer explicitly refuses when no answer is
  available.

These metrics are not a substitute for semantic LLM judging or human evaluation.
The report includes only measured values and clearly identifies the deterministic
method.

## Interpreting reports

- Retrieval metrics answer “did the system retrieve the relevant PDF page?”
- Generation metrics answer “did the generated answer match the reference, relate
  to the question, and stay grounded in retrieved context?”
- Unanswerable handling is evaluated on the deliberately unanswerable question.
- Compare metrics across providers only using the same dataset and top-k.
- Inspect `retrieved_passages`, `citations`, and `error` for every low-scoring row.

## Methodology

The PDF is extracted page-by-page with PyMuPDF. Text is split into overlapping
900-character chunks with 120-character overlap. LangChain's
`HuggingFaceEmbeddings` creates normalized embeddings with
`sentence-transformers/all-MiniLM-L6-v2`. LangChain Chroma uses cosine distance
and retrieves the top-k chunks. The retrieval threshold is 0.35 relevance score.
The answer provider receives retrieved context and returns a context-grounded
answer or an explicit fallback. Citations contain source document, PDF page,
and retrieval score.

Answerability is determined only from the highest retrieved semantic score:
the question is treated as answerable when that score is at least 0.35.
The ground-truth `answerable` dataset field is never passed to the pipeline.

Relevance rule: a chunk is relevant when its source document matches the dataset
record and its page number is in `relevant_pages`. Retrieval metrics are
macro-averaged over answerable questions.

## Dataset validation

The dataset validator checks required fields, unique question IDs, at least 30
records, at least one unanswerable record, and reference passages against physical
PDF pages.

## Testing

Run all tests:

```powershell
python -m pytest
```

Run syntax compilation and diff checks:

```powershell
python -m compileall -q src tests
git diff --check
```

Tests use temporary PDFs and mocks for external behavior. No live Ollama or Groq
API access is required.

## Limitations

- Semantic retrieval quality depends on the selected embedding model and the
  configured 0.35 threshold.
- Deterministic generation is reproducible but less capable than an external LLM.
- Token-overlap metrics do not fully capture semantics.
- Chunk boundaries and PDF extraction quality affect results.
- The current 31-question dataset is a focused benchmark, not a comprehensive
  evaluation of the textbook.

Possible improvements include stronger embeddings, reranking, hybrid retrieval,
query expansion, a semantic LLM judge with documented prompts and limitations,
human review, and a larger and more diverse dataset.

## Development status

The RAG pipeline and evaluation suite are implemented. The repository does not
automatically claim an evaluation succeeded: benchmark artifacts are produced only
after the runner completes. This project does not commit or push changes.
