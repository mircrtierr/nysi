"""
RAG Subsystem CLI Executable
Run via: `python -m nysi.rag [index | query | inspect]`
"""

import sys
from nysi.rag.document import Document
from nysi.rag.pipeline import RAGPipeline


def inspect_rag() -> None:
    """Displays RAG Subsystem status and document index statistics."""
    print("=" * 65)
    print(" NYSI RAG Subsystem Inspection")
    print("=" * 65)

    pipeline = RAGPipeline()
    docs = [
        Document(content="NYSI Byte-Level BPE Tokenizer converts text into subword token IDs."),
        Document(content="NYSI KV-Cache stores keys and values for fast incremental autoregressive generation."),
    ]
    num_chunks = pipeline.ingest_documents(docs)

    print(f"  Documents Ingested   : {len(docs)}")
    print(f"  Chunks Created       : {num_chunks}")
    print(f"  Vocabulary Size      : {len(pipeline.index.vocab)}")
    print(f"  Retrieval Engine     : TF-IDF Cosine Similarity + Keyword Boost")
    print(f"  Vector DB Dependency : None (0 external libraries)")
    print("=" * 65)


def query_rag(user_query: str = "tokenizer") -> None:
    """Executes a test retrieval query against indexed documents."""
    print("=" * 65)
    print(" NYSI RAG Query Engine Demonstration")
    print("=" * 65)

    pipeline = RAGPipeline()
    docs = [
        Document(content="The NYSI BPE tokenizer processes raw UTF-8 bytes into subwords."),
        Document(content="The Transformer model uses Sinusoidal Positional Encoding and Pre-LN blocks."),
    ]
    pipeline.ingest_documents(docs)

    results = pipeline.retriever.retrieve(user_query, top_k=2)

    print(f"Query: '{user_query}'\n")
    for r in results:
        print(f"  [Rank {r.rank}] Score: {r.score:.4f} | Matched: {r.matched_terms}")
        print(f"  Content: '{r.chunk.content}'\n")
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "inspect"):
        inspect_rag()
    elif args[0] in ("query", "search"):
        q = args[1] if len(args) > 1 else "tokenizer"
        query_rag(q)


if __name__ == "__main__":
    main()
