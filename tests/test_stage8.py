
from src.ingestion.pdf_loader import PDFLoader
from src.ingestion.document_processor import DocumentProcessor
from src.retrieval.text_chunker import TextChunker

from src.retrieval.metadata_filter import MetadataFilter
from src.retrieval.keyword_retriever import BM25KeywordRetriever


from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "documents"
    / "sample_business_knowledge_base.pdf"
)


def main():

    print("=" * 60)
    print("STAGE 8: METADATA FILTERING AND BM25")
    print("=" * 60)

    # --------------------------------------------------
    # STEP 1: Load PDF
    # --------------------------------------------------

    print("\nSTEP 1: LOAD PDF")

    pdf_loader = PDFLoader()

    pdf_data = pdf_loader.load_pdf(
        str(PDF_PATH)
    )

    # --------------------------------------------------
    # STEP 2: Process document
    # --------------------------------------------------

    print("\nSTEP 2: PROCESS DOCUMENT")

    document_processor = DocumentProcessor()

    processed_document = (
        document_processor.process_document(pdf_data)
    )

    # --------------------------------------------------
    # STEP 3: Generate chunks
    # --------------------------------------------------

    print("\nSTEP 3: GENERATE CHUNKS")

    text_chunker = TextChunker(
        chunk_size=120,
        chunk_overlap=30,
    )

    chunking_result = text_chunker.chunk_document(
        processed_document
    )

    print("Chunking result type:", type(chunking_result))

    if isinstance(chunking_result, dict):

        print(
            "Available result keys:",
            chunking_result.keys()
        )

        chunks = chunking_result["chunks"]
        print("\n" + "=" * 60)
        print("CHUNK STRUCTURE INSPECTION")
        print("=" * 60)

        print("Number of chunks:", len(chunks))
        print("First chunk type:", type(chunks[0]))
        print("First chunk keys:", list(chunks[0].keys()))

        print("\nComplete first chunk:")

        for key, value in chunks[0].items():
            print(f"\nField: {key}")
            print(f"Type: {type(value)}")
            print(f"Value: {str(value)[:500]}")

    else:

        chunks = chunking_result

    print(f"Total chunks: {len(chunks)}")

    # --------------------------------------------------
    # STEP 4: Metadata filtering
    # --------------------------------------------------

    print("\nSTEP 4: METADATA FILTERING")

    metadata_filter = MetadataFilter()

    page_three_chunks = (
        metadata_filter.filter_chunks(
            chunks=chunks,
            filters={
                "page_number": 3,
            },
        )
    )

    print(
        f"Chunks belonging to page 3: "
        f"{len(page_three_chunks)}"
    )

    for chunk in page_three_chunks:

        print(
            chunk["chunk_id"],
            chunk["page_number"],
        )

    # --------------------------------------------------
    # STEP 5: Initialize BM25
    # --------------------------------------------------

    print("\nSTEP 5: INITIALIZE BM25")

    keyword_retriever = BM25KeywordRetriever(
        chunks=chunks
    )

    print("\nBM25 INDEX INFORMATION")

    print(
        keyword_retriever.get_index_info()
    )

    # --------------------------------------------------
    # STEP 6: Keyword retrieval
    # --------------------------------------------------

    print("\nSTEP 6: BM25 KEYWORD SEARCH")

    test_queries = [
        "refund processing time",
        "track my order",
        "accepted payment methods",
        "employee pensions",
    ]

    for query in test_queries:

        print("\n" + "=" * 60)
        print(f"QUERY: {query}")
        print("=" * 60)

        results = keyword_retriever.search(
            query=query,
            top_k=3,
        )

        if not results:

            print("No results found.")

            continue

        for result in results:

            print("\nRank:", result["rank"])

            print(
                "BM25 score:",
                round(result["bm25_score"], 4),
            )

            print(
                "Chunk ID:",
                result["chunk_id"],
            )

            print(
                "Page:",
                result["page_number"],
            )

            print("Text:",result["chunk_text"][:350],)

            print("-" * 60)

    # --------------------------------------------------
    # STEP 7: BM25 with metadata filter
    # --------------------------------------------------

    print("\nSTEP 7: BM25 WITH METADATA FILTER")

    filtered_results = keyword_retriever.search(
        query="refund processing time",
        top_k=3,
        metadata_filters={
            "page_number": 3,
        },
    )

    for result in filtered_results:

        print(
            f"Rank: {result['rank']} | "
            f"Page: {result['page_number']} | "
            f"Score: {result['bm25_score']:.4f} | "
            f"Chunk: {result['chunk_id']}"
        )
        print("Text:", result["chunk_text"][:350])

    print("\nSTAGE 8 TEST COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
