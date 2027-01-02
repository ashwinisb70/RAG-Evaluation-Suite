# RAG Evaluation Summary

## Dataset

- Dataset size: **31**
- Answerable questions: **30**
- Deliberately unanswerable questions: **1**
- Generation provider: **deterministic**

## Retrieval metrics

| Metric | Aggregate score |
|---|---:|
| hit_rate_at_5 | 0.8333 |
| mrr | 0.6911 |
| precision_at_5 | 0.1956 |
| recall_at_5 | 0.8333 |

## Generation metrics

| Metric | Aggregate score |
|---|---:|
| answer_correctness | 0.2627 |
| answer_relevance | 0.2066 |
| faithfulness | 1.0000 |
| unanswerable_handling | 1.0000 |

## Interpretation

Retrieval and generation metrics are reported separately. Retrieval scores measure whether the PDF page identified as relevant was returned within the configured top-k results. Generation scores are deterministic lexical measures and do not constitute a human or LLM-judge assessment. Aggregate scores are averages over the applicable questions; unanswerable handling is evaluated separately.

The retrieval aggregate is macro-averaged over 30 answerable questions. Answer correctness, answer relevance, and faithfulness are macro-averaged over 30 answerable questions. Unanswerable handling is macro-averaged over 1 unanswerable question.

Lexical metrics are proxies, not human or LLM judgment. In particular, faithfulness is the proportion of answer tokens that overlap with retrieved context; a faithfulness score of 1.0 means lexical overlap, not guaranteed factual correctness or semantic entailment.

## Evaluation methodology

The PDF was extracted page-by-page with PyMuPDF, split into overlapping 900-character chunks, embedded with sentence-transformers/all-MiniLM-L6-v2 using LangChain HuggingFaceEmbeddings, indexed in LangChain Chroma, and queried at top-k=5. Answerability is inferred from the highest retrieval relevance score using a 0.35 similarity threshold; ground-truth labels are not used during inference. The configured generation provider answered from retrieved context. All generation metrics are deterministic lexical metrics.

Relevance rule: a retrieved page is relevant when its source document is `data/thinkpython2.pdf` and its page number is in the question's `relevant_pages`. Retrieval is performed at chunk level, but metrics are converted to a deduplicated page sequence before applying K. Duplicate chunks from the same page are removed before ranking. Precision@K uses the first K unique retrieved pages, Recall@K uses unique relevant pages, MRR uses the first relevant unique retrieved page, and Hit Rate@K is 1 when at least one relevant unique page appears in the first K.

Metric formulas:

- Precision@K = number of unique relevant pages in top K / min(K, number of unique retrieved pages). If no pages are retrieved, Precision@K is 0.
- Recall@K = number of unique relevant pages in top K / number of relevant pages.
- MRR = reciprocal rank of the first unique relevant retrieved page.
- Hit Rate@K = 1 if at least one unique relevant page appears in top K, otherwise 0.

Answerability is inferred only from retrieved context: the highest semantic retrieval score must meet the configured similarity threshold. Ground-truth `answerable` labels are never supplied to the pipeline.

The threshold of 0.35 is retained for this run. For this run, one deliberately unanswerable example is insufficient to establish that this threshold generalizes to other datasets or real-world queries.

Generation metrics are independent for answerable questions. For unanswerable questions, correctness, relevance, and faithfulness are excluded from the answerable generation aggregate; unanswerable handling is reported separately.

## Limitations and possible improvements

- Semantic retrieval quality depends on the selected embedding model and configured 0.35 threshold.
- The 0.35 threshold is benchmark-specific; one unanswerable example does not establish generalization.
- Deterministic generation and scoring are reproducible but limited compared with a capable LLM.
- Answer correctness, relevance, and faithfulness use token overlap rather than semantic judgment.
- PDF extraction and chunk boundaries can affect retrieval.
- Optional Ollama and Groq providers can be configured, but require local/server availability and API credentials.
- Improve this suite with stronger embeddings, reranking, a larger diverse dataset, semantic judge prompts, and human review.

## Actual measured results

The tables above contain only results produced by the evaluation run. No benchmark result is fabricated.
