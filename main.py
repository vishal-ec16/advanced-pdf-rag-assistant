
"""
Main application entry point.

Advanced PDF RAG Assistant

Pipeline stages:
1. PDF ingestion
2. Document processing
3. Text chunking
4. Embedding generation
5. FAISS vector indexing
6. BM25 keyword indexing
7. Hybrid retrieval using FAISS + BM25
8. Reciprocal Rank Fusion
9. Query rewriting
10. Cross-Encoder reranking
11. Relevance validation
12. Grounded LLM answer generation
13. Structured source references
14. Not-found handling
15. RAG evaluation
16. JSON and CSV evaluation reports
"""

from pathlib import Path
from typing import Any

from src.ingestion.pdf_loader import (
    PDFLoader,
    PDFLoaderError,
)

from src.ingestion.document_processor import (
    DocumentProcessor,
    DocumentProcessorError,
)

from src.retrieval.text_chunker import (
    TextChunker,
    TextChunkerError,
)

from src.retrieval.embedding_generator import (
    EmbeddingGenerator,
    EmbeddingGeneratorError,
)

from src.retrieval.vector_store import (
    FAISSVectorStore,
    VectorStoreError,
)

from src.retrieval.keyword_retriever import (
    BM25KeywordRetriever,
    KeywordRetrieverError,
)

from src.retrieval.hybrid_retriever import (
    HybridRetriever,
    HybridRetrieverError,
)

from src.retrieval.query_rewriter import (
    QueryRewriter,
    QueryRewriterError,
)

from src.retrieval.reranker import (
    CrossEncoderReranker,
    RerankerError,
)

from src.generation.answer_generator import (
    RAGAnswerGenerator,
    AnswerGeneratorError,
)

from src.evaluation.dataset_loader import (
    RAGDatasetLoader,
    DatasetLoaderError,
)

from src.evaluation.rag_evaluator import (
    RAGEvaluator,
    RAGEvaluatorError,
)

from src.evaluation.evaluation_report import (
    EvaluationReportGenerator,
    EvaluationReportError,
)


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "sample_business_knowledge_base.pdf"
)

EVALUATION_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_test_dataset.json"
)

REPORT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "reports"
)

# Text chunking
CHUNK_SIZE = 120
CHUNK_OVERLAP = 30

# Retrieval configuration
TOP_K = 3
SEMANTIC_TOP_K = 5
KEYWORD_TOP_K = 5

SIMILARITY_THRESHOLD = 0.30
MIN_BM25_SCORE = 0.0

# Reciprocal Rank Fusion
RRF_K = 60

# Cross-Encoder configuration
RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

RERANKER_BATCH_SIZE = 16

# Initial experimental threshold.
# This must be calibrated using evaluation results.
RERANK_THRESHOLD = -1.5

# Evaluation configuration
EVALUATION_K = 3

RUN_DEMO_QUERIES = True
RUN_DATASET_EVALUATION = True


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def display_dictionary(
    title: str,
    data: dict[str, Any],
) -> None:
    """Display dictionary information."""

    print(f"\n{title}")
    print("-" * 60)

    for key, value in data.items():
        print(f"{key}: {value}")


def display_search_results(
    query: str,
    results: list[dict[str, Any]],
) -> None:
    """Display hybrid retrieval results before reranking."""

    print("\n" + "=" * 60)
    print(f"HYBRID SEARCH QUERY: {query}")
    print("=" * 60)

    if not results:
        print("No candidate chunks were retrieved.")
        return

    for result in results:

        print(
            f"\nHybrid rank: "
            f"{result.get('hybrid_rank')}"
        )

        print(
            f"RRF score: "
            f"{result.get('rrf_score', 0.0):.6f}"
        )

        similarity_score = result.get(
            "similarity_score"
        )

        if similarity_score is not None:
            print(
                f"Semantic similarity: "
                f"{similarity_score:.4f}"
            )
        else:
            print("Semantic similarity: Not retrieved")

        bm25_score = result.get("bm25_score")

        if bm25_score is not None:
            print(
                f"BM25 score: {bm25_score:.4f}"
            )
        else:
            print("BM25 score: Not retrieved")

        print(
            f"Semantic rank: "
            f"{result.get('semantic_rank')}"
        )

        print(
            f"Keyword rank: "
            f"{result.get('keyword_rank')}"
        )

        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source file: {result['source_file']}")
        print(f"Page number: {result['page_number']}")

        print("\nRetrieved text:")
        print(result["chunk_text"])

        print("-" * 60)


def display_reranked_results(
    query: str,
    results: list[dict[str, Any]],
) -> None:
    """Display chunks after Cross-Encoder reranking."""

    print("\n" + "=" * 60)
    print("CROSS-ENCODER RERANKING RESULTS")
    print(f"Original question: {query}")
    print("=" * 60)

    if not results:
        print("No chunks available after reranking.")
        return

    for result in results:

        print(
            f"\nRerank position: "
            f"{result.get('rerank_rank')}"
        )

        print(
            f"Cross-Encoder score: "
            f"{result.get('rerank_score', 0.0):.4f}"
        )

        print(
            f"Previous hybrid rank: "
            f"{result.get('hybrid_rank')}"
        )

        print(
            f"Previous RRF score: "
            f"{result.get('rrf_score', 0.0):.6f}"
        )

        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source file: {result['source_file']}")
        print(f"Page number: {result['page_number']}")

        print("\nRetrieved text:")
        print(result["chunk_text"])

        print("-" * 60)


def display_rag_answer(
    rag_result: dict[str, Any],
) -> None:
    """Display generated answer and source references."""

    print("\nGENERATED ANSWER")
    print("-" * 60)

    print(rag_result["answer"])

    print("\nRAG INFORMATION")
    print("-" * 60)

    print(
        f"Retrieved chunks: "
        f"{rag_result['retrieved_chunk_count']}"
    )

    print(
        f"Relevant chunks: "
        f"{rag_result['relevant_chunk_count']}"
    )

    print(f"Status: {rag_result['status']}")

    # -----------------------------------------------------
    # RELEVANCE VALIDATION DIAGNOSTICS
    # -----------------------------------------------------

    diagnostics = rag_result.get(
        "relevance_diagnostics",
        {},
    )

    if diagnostics:

        print("\nRELEVANCE VALIDATION")
        print("-" * 60)

        print(
            f"Reranker threshold: "
            f"{diagnostics.get('rerank_threshold')}"
        )

        print(
            f"Similarity threshold: "
            f"{diagnostics.get('similarity_threshold')}"
        )

        print(
            f"Accepted chunk IDs: "
            f"{diagnostics.get('accepted_chunk_ids')}"
        )

        print(
            f"Rejected chunk IDs: "
            f"{diagnostics.get('rejected_chunk_ids')}"
        )

        print(
            f"Accepted reranker scores: "
            f"{diagnostics.get('accepted_rerank_scores')}"
        )

        print(
            f"Rejected reranker scores: "
            f"{diagnostics.get('rejected_rerank_scores')}"
        )

    # -----------------------------------------------------
    # SOURCE REFERENCES
    # -----------------------------------------------------

    print("\nSOURCE REFERENCES")
    print("-" * 60)

    sources = rag_result["sources"]

    if not sources:
        print("No source references available.")
        return

    for index, source in enumerate(sources, start=1):

        print(f"\nSource {index}")

        print(f"File: {source['source_file']}")
        print(f"Page: {source['page_number']}")
        print(f"Chunk ID: {source['chunk_id']}")

        similarity_score = source.get(
            "similarity_score"
        )

        if similarity_score is not None:
            print(
                f"Semantic similarity: "
                f"{similarity_score:.4f}"
            )
        else:
            print("Semantic similarity: Not available")

        bm25_score = source.get("bm25_score")

        if bm25_score is not None:
            print(f"BM25 score: {bm25_score:.4f}")

        print(
            f"Semantic rank: "
            f"{source.get('semantic_rank')}"
        )

        print(
            f"Keyword rank: "
            f"{source.get('keyword_rank')}"
        )

        print(
            f"Hybrid rank: "
            f"{source.get('hybrid_rank')}"
        )

        rrf_score = source.get("rrf_score")

        if rrf_score is not None:
            print(f"RRF score: {rrf_score:.6f}")

        rerank_score = source.get("rerank_score")

        if rerank_score is not None:
            print(
                f"Cross-Encoder score: "
                f"{rerank_score:.4f}"
            )

        rerank_rank = source.get("rerank_rank")

        if rerank_rank is not None:
            print(f"Rerank position: {rerank_rank}")


# ---------------------------------------------------------
# QUERY PROCESSING
# ---------------------------------------------------------

def retrieve_and_rerank(
    query: str,
    query_rewriter: QueryRewriter,
    embedding_generator: EmbeddingGenerator,
    hybrid_retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
) -> list[dict[str, Any]]:
    """
    Execute query rewriting, hybrid retrieval and reranking.

    Rewritten query:
        Used for embedding and hybrid retrieval.

    Original query:
        Used for Cross-Encoder reranking.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    # -----------------------------------------------------
    # STEP A: QUERY REWRITING
    # -----------------------------------------------------

    try:

        rewritten_query = query_rewriter.rewrite_query(
            query
        )

        if (
            not isinstance(rewritten_query, str)
            or not rewritten_query.strip()
        ):
            raise QueryRewriterError(
                "Query rewriter returned an empty query."
            )

    except QueryRewriterError as error:

        print(
            f"Query rewriting failed: {error}"
        )

        print(
            "Falling back to original query."
        )

        rewritten_query = query

    # -----------------------------------------------------
    # STEP B: QUERY EMBEDDING
    # -----------------------------------------------------

    query_embedding = (
        embedding_generator.generate_query_embedding(
            rewritten_query
        )
    )

    # -----------------------------------------------------
    # STEP C: HYBRID RETRIEVAL
    # -----------------------------------------------------

    search_results = hybrid_retriever.search(
        query=rewritten_query,
        query_embedding=query_embedding,
        top_k=TOP_K,
        semantic_top_k=SEMANTIC_TOP_K,
        keyword_top_k=KEYWORD_TOP_K,
        min_similarity_score=SIMILARITY_THRESHOLD,
        min_bm25_score=MIN_BM25_SCORE,
        metadata_filters=None,
    )

    # -----------------------------------------------------
    # STEP D: CROSS-ENCODER RERANKING
    # -----------------------------------------------------

    reranked_results = reranker.rerank(
        query=query,
        chunks=search_results,
        top_k=TOP_K,
    )

    return reranked_results


def process_query(
    query: str,
    query_rewriter: QueryRewriter,
    embedding_generator: EmbeddingGenerator,
    hybrid_retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    answer_generator: RAGAnswerGenerator,
    display_details: bool = True,
) -> dict[str, Any]:
    """Execute the complete RAG pipeline for one question."""

    if display_details:

        print("\n" + "=" * 60)
        print(f"ORIGINAL USER QUESTION: {query}")
        print("=" * 60)

        print(
            "\nSTEP A: QUERY REWRITING, EMBEDDING AND RETRIEVAL"
        )

    reranked_results = retrieve_and_rerank(
        query=query,
        query_rewriter=query_rewriter,
        embedding_generator=embedding_generator,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    if display_details:

        print(
            "\nRetrieval and reranking completed."
        )

        display_reranked_results(
            query=query,
            results=reranked_results,
        )

        print("\nSTEP B: RELEVANCE VALIDATION AND ANSWER GENERATION")

    rag_result = answer_generator.generate_answer(
        query=query,
        retrieved_chunks=reranked_results,
    )

    if display_details:
        display_rag_answer(rag_result)

    return rag_result


# ---------------------------------------------------------
# DEMONSTRATION QUERIES
# ---------------------------------------------------------

def run_demo_queries(
    query_rewriter: QueryRewriter,
    embedding_generator: EmbeddingGenerator,
    hybrid_retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    answer_generator: RAGAnswerGenerator,
) -> None:
    """Run the original five demonstration questions."""

    print("\n" + "=" * 60)
    print("DEMONSTRATION: FIVE SAMPLE QUESTIONS")
    print("=" * 60)

    test_queries = [
        "What is the refund eligibility period?",
        "How can I track my order?",
        "What payment methods are accepted?",
        "What is the company's policy on employee pensions?",
        "How long does it take to process a refund?",
    ]

    for index, query in enumerate(test_queries, start=1):

        print(
            f"\nDEMONSTRATION QUESTION {index}/{len(test_queries)}"
        )

        process_query(
            query=query,
            query_rewriter=query_rewriter,
            embedding_generator=embedding_generator,
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            answer_generator=answer_generator,
            display_details=True,
        )


# ---------------------------------------------------------
# EVALUATION DISPLAY
# ---------------------------------------------------------

def display_evaluation_results(
    evaluation_results: dict[str, Any],
) -> None:
    """Display aggregate and question-level evaluation results."""

    print("\n" + "=" * 60)
    print("RAG EVALUATION RESULTS")
    print("=" * 60)

    print("\nEVALUATION SUMMARY")
    print("-" * 60)

    print(
        f"Total questions: "
        f"{evaluation_results['total_questions']}"
    )

    print(
        f"Answerable questions: "
        f"{evaluation_results['answerable_questions']}"
    )

    print(
        f"Unanswerable questions: "
        f"{evaluation_results['unanswerable_questions']}"
    )

    print("\nRETRIEVAL METRICS")
    print("-" * 60)

    retrieval_metrics = evaluation_results[
        "retrieval_metrics"
    ]

    for metric, value in retrieval_metrics.items():
        print(f"{metric}: {value}")

    print("\nABSTENTION METRICS")
    print("-" * 60)

    abstention_metrics = evaluation_results[
        "abstention_metrics"
    ]

    for metric, value in abstention_metrics.items():
        print(f"{metric}: {value}")

    print("\nQUESTION-LEVEL SUMMARY")
    print("-" * 60)

    for result in evaluation_results["question_results"]:

        print(
            f"\nQuestion ID: "
            f"{result.get('question_id')}"
        )

        print(
            f"Question: "
            f"{result.get('question')}"
        )

        print(
            f"Answerable: "
            f"{result.get('answerable')}"
        )

        print(
            f"Retrieved chunks: "
            f"{result.get('retrieved_chunk_ids', [])}"
        )

        print(
            f"Status: "
            f"{result.get('status')}"
        )

        if result.get("answerable"):

            print(
                f"Retrieval metrics: "
                f"{result.get('retrieval_metrics')}"
            )

        else:

            print(
                f"Correct abstention: "
                f"{result.get('correct_abstention')}"
            )


# ---------------------------------------------------------
# RUN DATASET EVALUATION
# ---------------------------------------------------------

def run_dataset_evaluation(
    query_rewriter: QueryRewriter,
    embedding_generator: EmbeddingGenerator,
    hybrid_retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    answer_generator: RAGAnswerGenerator,
) -> None:
    """
    Evaluate the RAG pipeline using the evaluation dataset.
    """

    print("\n" + "=" * 60)
    print("STAGE 14: FULL RAG DATASET EVALUATION")
    print("=" * 60)

    # -----------------------------------------------------
    # STEP 14A: LOAD EVALUATION DATASET
    # -----------------------------------------------------

    print("\nSTEP 14A: LOAD EVALUATION DATASET")

    dataset_loader = RAGDatasetLoader()

    dataset = dataset_loader.load_dataset(
        str(EVALUATION_DATASET_PATH)
    )

    dataset_summary = dataset_loader.get_dataset_summary(
        dataset
    )

    display_dictionary(
        "EVALUATION DATASET SUMMARY",
        dataset_summary,
    )

    print(
        f"\nDataset path: {EVALUATION_DATASET_PATH}"
    )

    # -----------------------------------------------------
    # STEP 14B: INITIALIZE EVALUATOR
    # -----------------------------------------------------

    print("\nSTEP 14B: INITIALIZE RAG EVALUATOR")

    evaluator = RAGEvaluator(
        k=EVALUATION_K
    )

    print("RAG evaluator initialized.")

    # -----------------------------------------------------
    # STEP 14C: DEFINE RETRIEVAL CALLBACK
    # -----------------------------------------------------

    def retrieval_function(
        question: str,
    ) -> list[dict[str, Any]]:
        """Retrieve and rerank chunks for one question."""

        results = retrieve_and_rerank(
            query=question,
            query_rewriter=query_rewriter,
            embedding_generator=embedding_generator,
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
        )

        # Display scores for threshold analysis.
        # These are the actual scores returned by the model.

        print("\nEVALUATION RETRIEVAL DIAGNOSTICS")
        print(f"Question: {question}")

        if not results:
            print("No candidate chunks retrieved.")

        for chunk in results:

            print(
                f"Chunk: {chunk['chunk_id']} | "
                f"Rerank score: "
                f"{chunk.get('rerank_score')} | "
                f"Rerank rank: "
                f"{chunk.get('rerank_rank')}"
            )

        return results

    # -----------------------------------------------------
    # STEP 14D: DEFINE ANSWER CALLBACK
    # -----------------------------------------------------

    def answer_function(
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate an answer using validated context."""

        return answer_generator.generate_answer(
            query=question,
            retrieved_chunks=retrieved_chunks,
        )

    # -----------------------------------------------------
    # STEP 14E: RUN EVALUATION
    # -----------------------------------------------------

    print("\nSTEP 14E: RUN FULL DATASET EVALUATION")

    print(
        f"Questions to evaluate: {len(dataset)}"
    )

    evaluation_results = evaluator.evaluate(
        dataset=dataset,
        retrieval_function=retrieval_function,
        answer_function=answer_function,
    )

    print(
        "\nFull dataset evaluation completed successfully."
    )

    # -----------------------------------------------------
    # STEP 14F: DISPLAY EVALUATION RESULTS
    # -----------------------------------------------------

    print("\nSTEP 14F: DISPLAY EVALUATION RESULTS")

    display_evaluation_results(
        evaluation_results
    )

    # -----------------------------------------------------
    # STEP 14G: GENERATE EVALUATION REPORTS
    # -----------------------------------------------------

    print("\nSTEP 14G: GENERATE JSON AND CSV REPORTS")

    report_generator = EvaluationReportGenerator(
        output_dir=str(REPORT_OUTPUT_DIR)
    )

    report_paths = report_generator.generate_reports(
        evaluation_results
    )

    print("\nEvaluation reports generated successfully.")

    print(
        f"JSON report: "
        f"{report_paths['json_report']}"
    )

    print(
        f"CSV report: "
        f"{report_paths['csv_report']}"
    )

    print("\n" + "=" * 60)
    print("FULL RAG DATASET EVALUATION COMPLETED")
    print("=" * 60)


# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------

def main() -> None:

    print("=" * 60)
    print("ADVANCED PDF RAG ASSISTANT")
    print(
        "STAGE 15: RAG PIPELINE "
        "+ RELEVANCE VALIDATION + EVALUATION"
    )
    print("=" * 60)

    print(
        f"\nSemantic similarity threshold: "
        f"{SIMILARITY_THRESHOLD}"
    )

    print(f"Minimum BM25 score: {MIN_BM25_SCORE}")
    print(f"RRF constant: {RRF_K}")

    print(f"Reranker model: {RERANKER_MODEL}")

    print(
        f"Reranker relevance threshold: "
        f"{RERANK_THRESHOLD}"
    )

    try:

        # -------------------------------------------------
        # STEP 1: LOAD PDF
        # -------------------------------------------------

        print("\nSTEP 1: LOAD PDF")

        pdf_loader = PDFLoader()

        pdf_data = pdf_loader.load_pdf(
            PDF_PATH
        )

        print("PDF loaded successfully.")

        # -------------------------------------------------
        # STEP 2: PROCESS DOCUMENT
        # -------------------------------------------------

        print("\nSTEP 2: PROCESS DOCUMENT")

        document_processor = DocumentProcessor()

        processed_document = (
            document_processor.process_document(
                pdf_data
            )
        )

        print("Document processing completed.")

        # -------------------------------------------------
        # STEP 3: GENERATE TEXT CHUNKS
        # -------------------------------------------------

        print("\nSTEP 3: GENERATE TEXT CHUNKS")

        text_chunker = TextChunker(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        chunked_document = (
            text_chunker.chunk_document(
                processed_document
            )
        )

        chunks = chunked_document["chunks"]

        print(f"Generated chunks: {len(chunks)}")

        # -------------------------------------------------
        # STEP 4: INITIALIZE EMBEDDING GENERATOR
        # -------------------------------------------------

        print("\nSTEP 4: INITIALIZE EMBEDDING GENERATOR")

        embedding_generator = EmbeddingGenerator(
            model_name=(
                "sentence-transformers/all-MiniLM-L6-v2"
            ),
            batch_size=32,
        )

        # -------------------------------------------------
        # STEP 5: GENERATE DOCUMENT EMBEDDINGS
        # -------------------------------------------------

        print("\nSTEP 5: GENERATE DOCUMENT EMBEDDINGS")

        embedding_data = (
            embedding_generator.generate_embeddings(
                chunks
            )
        )

        embeddings = embedding_data["embeddings"]

        indexed_chunks = embedding_data["chunks"]

        print(
            f"Generated embedding matrix: "
            f"{embeddings.shape}"
        )

        # -------------------------------------------------
        # STEP 6: INITIALIZE FAISS VECTOR STORE
        # -------------------------------------------------

        print("\nSTEP 6: INITIALIZE FAISS VECTOR STORE")

        vector_store = FAISSVectorStore(
            embedding_dimension=(
                embedding_generator.embedding_dimension
            )
        )

        # -------------------------------------------------
        # STEP 7: ADD EMBEDDINGS TO FAISS
        # -------------------------------------------------

        print("\nSTEP 7: ADD EMBEDDINGS TO FAISS")

        vector_store.add_embeddings(
            embeddings=embeddings,
            chunks=indexed_chunks,
        )

        print(
            "FAISS vector indexing completed successfully."
        )

        display_dictionary(
            "FAISS INDEX INFORMATION",
            vector_store.get_index_info(),
        )

        # -------------------------------------------------
        # STEP 8: INITIALIZE BM25 KEYWORD RETRIEVER
        # -------------------------------------------------

        print("\nSTEP 8: INITIALIZE BM25 KEYWORD RETRIEVER")

        keyword_retriever = BM25KeywordRetriever(
            chunks=indexed_chunks
        )

        display_dictionary(
            "BM25 INDEX INFORMATION",
            keyword_retriever.get_index_info(),
        )

        # -------------------------------------------------
        # STEP 9: INITIALIZE HYBRID RETRIEVER
        # -------------------------------------------------

        print("\nSTEP 9: INITIALIZE HYBRID RETRIEVER")

        hybrid_retriever = HybridRetriever(
            vector_store=vector_store,
            keyword_retriever=keyword_retriever,
            rrf_k=RRF_K,
        )

        # -------------------------------------------------
        # STEP 10: INITIALIZE QUERY REWRITER
        # -------------------------------------------------

        print("\nSTEP 10: INITIALIZE QUERY REWRITER")

        query_rewriter = QueryRewriter()

        print("Query rewriter initialized.")

        # -------------------------------------------------
        # STEP 11: INITIALIZE CROSS-ENCODER RERANKER
        # -------------------------------------------------

        print("\nSTEP 11: INITIALIZE CROSS-ENCODER RERANKER")

        reranker = CrossEncoderReranker(
            model_name=RERANKER_MODEL,
            batch_size=RERANKER_BATCH_SIZE,
        )

        display_dictionary(
            "RERANKER INFORMATION",
            reranker.get_index_info(),
        )

        # -------------------------------------------------
        # STEP 12: INITIALIZE RAG ANSWER GENERATOR
        # -------------------------------------------------

        print("\nSTEP 12: INITIALIZE RAG ANSWER GENERATOR")

        answer_generator = RAGAnswerGenerator(
            similarity_threshold=SIMILARITY_THRESHOLD,
            rerank_threshold=RERANK_THRESHOLD,
        )

        print("RAG answer generator initialized.")

        # -------------------------------------------------
        # STEP 13: RUN DEMONSTRATION QUERIES
        # -------------------------------------------------

        if RUN_DEMO_QUERIES:

            print(
                "\nSTEP 13: RUN DEMONSTRATION QUERIES"
            )

            run_demo_queries(
                query_rewriter=query_rewriter,
                embedding_generator=embedding_generator,
                hybrid_retriever=hybrid_retriever,
                reranker=reranker,
                answer_generator=answer_generator,
            )

        # -------------------------------------------------
        # STEP 14: RUN FULL DATASET EVALUATION
        # -------------------------------------------------

        if RUN_DATASET_EVALUATION:

            run_dataset_evaluation(
                query_rewriter=query_rewriter,
                embedding_generator=embedding_generator,
                hybrid_retriever=hybrid_retriever,
                reranker=reranker,
                answer_generator=answer_generator,
            )

        # -------------------------------------------------
        # STEP 15: PIPELINE COMPLETION
        # -------------------------------------------------

        print("\n" + "=" * 60)

        print(
            "ADVANCED PDF RAG ASSISTANT "
            "COMPLETED SUCCESSFULLY."
        )

        print("=" * 60)

    except (
        PDFLoaderError,
        DocumentProcessorError,
        TextChunkerError,
        EmbeddingGeneratorError,
        VectorStoreError,
        KeywordRetrieverError,
        HybridRetrieverError,
        QueryRewriterError,
        RerankerError,
        AnswerGeneratorError,
        DatasetLoaderError,
        RAGEvaluatorError,
        EvaluationReportError,
    ) as error:

        print("\n" + "=" * 60)
        print(f"PIPELINE FAILED: {error}")
        print("=" * 60)


# ---------------------------------------------------------
# APPLICATION ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
