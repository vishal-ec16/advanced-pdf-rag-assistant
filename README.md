# Advanced PDF RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system that enables users to ask natural-language questions about PDF documents and receive context-grounded answers with source citations.

This project implements an advanced RAG pipeline with semantic retrieval, keyword search, hybrid retrieval, query rewriting, cross-encoder reranking, answer generation, and retrieval evaluation.

The system is designed to improve retrieval relevance, reduce unsupported answers, and provide traceable responses using document-level metadata.

---

## Key Features

- **PDF ingestion:** Extracts text and metadata from PDF documents using PyMuPDF.
- **Text preprocessing and chunking:** Cleans extracted text and divides documents into overlapping chunks while preserving page-level metadata.
- **Semantic embeddings:** Generates dense vector embeddings using Sentence Transformers.
- **Vector search:** Uses FAISS for efficient similarity-based retrieval.
- **Keyword retrieval:** Implements BM25 for lexical matching.
- **Hybrid retrieval:** Combines semantic and keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Query rewriting:** Expands user queries to improve retrieval coverage while preserving the original intent.
- **Cross-encoder reranking:** Reorders retrieved chunks according to query-document relevance.
- **Grounded answer generation:** Uses the OpenAI API to generate answers based on retrieved document context.
- **Source citations:** Includes source file, page number, and chunk ID in generated answers.
- **Abstention handling:** Returns a not-found result when the retrieved context does not sufficiently support an answer.
- **RAG evaluation:** Evaluates retrieval performance and answerability classification using a labelled test dataset.
- **Evaluation reports:** Generates timestamped JSON reports and question-level CSV results.

---

## Architecture

```mermaid
flowchart TD
    A[PDF Documents] --> B[PDF Loader]
    B --> C[Document Processing]
    C --> D[Text Chunking]
    D --> E[Embedding Generation]
    E --> F[FAISS Vector Store]
    D --> G[BM25 Keyword Index]

    H[User Query] --> I[Query Rewriting]
    I --> J[Semantic Retrieval]
    I --> K[Keyword Retrieval]

    F --> J
    G --> K

    J --> L[Hybrid Retrieval - RRF]
    K --> L
    L --> M[Cross-Encoder Reranking]
    M --> N[Relevance Threshold]
    N --> O{Relevant Context?}

    O -->|Yes| P[Prompt Builder]
    P --> Q[OpenAI LLM]
    Q --> R[Grounded Answer + Citations]

    O -->|No| S[Not Found Response]

    T[Evaluation Dataset] --> U[RAG Evaluator]
    M --> U
    R --> U
    S --> U
    U --> V[Evaluation Metrics]
    V --> W[JSON and CSV Reports]
```

---

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python |
| PDF processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database/index | FAISS |
| Keyword retrieval | BM25 |
| Hybrid retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| LLM integration | OpenAI API |
| Configuration | python-dotenv |
| Evaluation | Custom Python evaluation framework |
| Testing | pytest |

---

## Project Structure

```text
advanced-pdf-rag-assistant/
│
├── data/
│   ├── documents/
│   │   └── sample_business_knowledge_base.pdf
│   ├── evaluation/
│   │   └── rag_test_dataset.json
│   └── processed/
│
├── outputs/
│   ├── logs/
│   ├── reports/
│   └── results/
│
├── src/
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   └── document_processor.py
│   │
│   ├── retrieval/
│   │   ├── text_chunker.py
│   │   ├── embedding_generator.py
│   │   ├── vector_store.py
│   │   ├── metadata_filter.py
│   │   ├── keyword_retriever.py
│   │   ├── hybrid_retriever.py
│   │   ├── query_rewriter.py
│   │   └── reranker.py
│   │
│   ├── generation/
│   │   ├── prompt_builder.py
│   │   ├── llm_client.py
│   │   └── answer_generator.py
│   │
│   ├── evaluation/
│   │   ├── dataset_loader.py
│   │   ├── retrieval_metrics.py
│   │   ├── rag_evaluator.py
│   │   └── evaluation_report.py
│   │
│   └── utils/
│       ├── config.py
│       └── logger.py
│
├── tests/
│   ├── test_dataset_loader.py
│   ├── test_retrieval_metrics.py
│   ├── test_rag_evaluator.py
│   └── test_evaluation_report.py
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## RAG Pipeline

### 1. Document ingestion and preprocessing

PDF documents are loaded and processed to extract:

- Document text
- Page numbers
- Source file information
- Document metadata

Text is normalised before being passed to the chunking stage.

### 2. Text chunking

Documents are divided into overlapping text chunks.

Current configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 120 words |
| Chunk overlap | 30 words |
| Step size | 90 words |
| Total chunks in sample document | 9 |

Chunks retain their source file, page number, and unique chunk identifier.

### 3. Embedding generation and vector indexing

The `all-MiniLM-L6-v2` embedding model converts text chunks into 384-dimensional vectors.

FAISS `IndexFlatIP` is used for exact similarity search over normalised vectors.

### 4. Hybrid retrieval

The system combines two retrieval approaches:

- Semantic retrieval using FAISS.
- Keyword retrieval using BM25.

Reciprocal Rank Fusion combines the rankings:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

This helps combine semantic and lexical relevance without directly comparing their differently scaled scores.

### 5. Query rewriting

The original query is rewritten to improve retrieval coverage through relevant terminology and alternative phrasing.

The rewritten query is used for retrieval, while the original user question is retained for answer generation.

### 6. Cross-encoder reranking

A cross-encoder evaluates query and retrieved-chunk pairs and assigns relevance scores.

The candidates are reordered based on these scores before the final context is selected.

### 7. Grounded answer generation

The selected chunks are passed to the LLM with instructions to:

- Answer using the supplied document context.
- Avoid unsupported claims.
- Include source citations.
- Abstain when the available context does not answer the question.

A relevance threshold prevents clearly unrelated retrieved content from being passed to answer generation.

---

## Evaluation

The project includes a labelled evaluation dataset containing **30 test questions**:

- 26 answerable questions.
- 4 unanswerable questions.

The evaluation framework measures retrieval effectiveness and whether the system correctly distinguishes answerable from unanswerable questions.

### Retrieval metrics

| Metric | Result |
|---|---:|
| Hit Rate@3 | 1.0000 |
| Precision@3 | 0.3333 |
| Recall@3 | 1.0000 |
| MRR@3 | 0.9423 |

### Answerability and abstention results

| Metric | Result |
|---|---:|
| Answerable questions successfully answered | 26 / 26 |
| False abstentions | 0 |
| Answerable coverage | 100% |
| Correctly classified questions | 30 / 30 |
| Answerability accuracy | 100% |
| Correct abstentions | 4 / 4 |
| Incorrect answers to unanswerable questions | 0 |

**Interpretation:** All expected relevant chunks were retrieved within the top three results for the answerable evaluation questions. The average precision is lower because the top-three results can contain non-relevant chunks even when the expected relevant chunk is present.

The evaluation results are based on the included sample knowledge base and test dataset; they should not be interpreted as a guarantee of performance on arbitrary PDFs.

### Generated reports

The evaluation pipeline generates:

- `rag_evaluation_report.json` — overall metrics, answerability metrics, abstention metrics, and question-level results.
- `rag_question_results.csv` — question-level retrieval and classification results.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd advanced-pdf-rag-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=your_available_model
```

Do not commit your `.env` file or expose API credentials in source code.

### 5. Run the application

```bash
python main.py
```

The main script runs the configured RAG workflow and evaluation process.

### 6. Run tests

```bash
python -m pytest tests/ -v
```

---

## Example Questions

Using the included sample business knowledge base, example questions include:

- What is the refund eligibility period?
- How long does a refund take to appear?
- How can customers track their orders?
- What should customers do if an order arrives damaged?
- What payment methods are supported?
- What warranty coverage is provided?

An unsupported question, such as a question about an employee pension policy, should result in a not-found response rather than an invented answer.

---

## Design Considerations and Limitations

- The current implementation uses an in-memory FAISS index.
- The sample knowledge base is a small, fictional business document.
- BM25 does not inherently handle every morphological variation or synonym.
- Retrieval precision can be improved by tuning chunking, candidate counts, and reranking.
- Cross-encoder scores are relevance scores, not probabilities.
- The relevance threshold is calibrated against the current evaluation dataset and may need adjustment for other document collections.
- LLM-generated answers can still contain errors; source citations and grounded prompting reduce, but do not eliminate, this risk.
- The evaluation dataset is intentionally small and does not establish general-purpose RAG performance.

---

## Future Improvements

Potential extensions include:

- Persistent vector storage.
- Support for multiple PDF documents and document collections.
- More advanced metadata-aware retrieval.
- Improved chunking strategies.
- Broader evaluation datasets and answer-quality evaluation.
- API deployment using FastAPI.
- Containerisation and production deployment.
- Monitoring and retrieval performance tracking.

---

## Learning Outcomes

This project demonstrates practical implementation of:

- Document ingestion and preprocessing.
- Text chunking and embedding generation.
- Vector similarity search.
- Lexical and semantic retrieval.
- Hybrid retrieval and Reciprocal Rank Fusion.
- Query rewriting and cross-encoder reranking.
- LLM integration and grounded generation.
- Citation-aware responses and abstention.
- Retrieval evaluation and automated reporting.
- Modular Python architecture and unit testing.

---

## Author

Developed as a hands-on AI Engineering project focused on building and evaluating an advanced Retrieval-Augmented Generation system.

