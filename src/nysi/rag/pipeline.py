"""
RAG Pipeline orchestrating document ingestion, chunking, lexical/semantic/hybrid retrieval,
context injection, generation, and retrieval metric collection.
"""

from dataclasses import dataclass
import time
from typing import Any, Sequence
from nysi.chat.session import ChatSession
from nysi.embeddings.index import SemanticIndex
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import GenerationResult, TextGenerator
from nysi.rag.chunker import Chunker, DocumentChunk
from nysi.rag.context import RAGContext, format_rag_context
from nysi.rag.document import Document
from nysi.rag.index import DocumentIndex
from nysi.rag.retriever import RetrievalResult, Retriever


@dataclass
class RAGEvaluationMetrics:
    """Retrieval evaluation metrics collected for RAG queries."""

    query: str
    retrieval_latency_ms: float
    retrieved_chunk_count: int
    top_score: float
    precision_at_k: float
    mrr: float
    context_token_count: int


@dataclass
class RAGResponse:
    """Complete output package containing generated answer, retrieved context, and metrics."""

    query: str
    response_text: str
    rag_context: RAGContext
    generation_result: GenerationResult | None
    metrics: RAGEvaluationMetrics


class RAGPipeline:
    """
    End-to-End Retrieval-Augmented Generation (RAG) Pipeline supporting Lexical, Semantic, and Hybrid search modes.
    """

    def __init__(
        self,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        embedding_model: DenseEmbeddingModel | None = None,
    ) -> None:
        self.chunker = Chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.index = DocumentIndex()
        self.embedding_model = embedding_model if embedding_model is not None else DenseEmbeddingModel()
        self.semantic_index = SemanticIndex()

        self.retriever = Retriever(
            index=self.index,
            embedding_model=self.embedding_model,
            semantic_index=self.semantic_index,
        )

    def ingest_documents(self, documents: Sequence[Document]) -> int:
        """Ingests, chunks, and indexes a list of Document objects into both lexical and semantic indices."""
        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)

        self.index.add_chunks(all_chunks)

        # Build vocabulary on chunk texts and generate embeddings
        chunk_texts = [c.content for c in all_chunks]
        if chunk_texts:
            self.embedding_model.train_on_corpus(chunk_texts)
            for c in all_chunks:
                emb = self.embedding_model.encode(c.content)
                self.semantic_index.add(c.chunk_id, emb, metadata=c.metadata)

        return len(all_chunks)

    def ingest_file(self, filepath: str) -> int:
        """Ingests and chunks a text file from disk."""
        chunks = self.chunker.chunk_file(filepath)
        self.index.add_chunks(chunks)

        chunk_texts = [c.content for c in chunks]
        if chunk_texts:
            self.embedding_model.train_on_corpus(chunk_texts)
            for c in chunks:
                emb = self.embedding_model.encode(c.content)
                self.semantic_index.add(c.chunk_id, emb, metadata=c.metadata)

        return len(chunks)

    def generate_rag_response(
        self,
        query: str,
        generator: TextGenerator,
        chat_session: ChatSession | None = None,
        config: GenerationConfig | None = None,
        top_k: int = 3,
        max_context_tokens: int = 256,
        mode: str = "hybrid",
        lexical_weight: float = 0.5,
        semantic_weight: float = 0.5,
    ) -> RAGResponse:
        """
        Executes end-to-end RAG query using specified mode ("lexical", "semantic", "hybrid").
        """
        t0 = time.time()
        results = self.retriever.retrieve(
            query,
            top_k=top_k,
            mode=mode,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
        )
        retrieval_ms = (time.time() - t0) * 1000.0

        rag_ctx = format_rag_context(
            results,
            max_tokens=max_context_tokens,
            tokenizer=generator.tokenizer,
        )

        top_score = results[0].score if results else 0.0
        mrr = 1.0 / results[0].rank if results else 0.0
        precision_k = len(results) / float(top_k) if top_k > 0 else 0.0

        metrics = RAGEvaluationMetrics(
            query=query,
            retrieval_latency_ms=retrieval_ms,
            retrieved_chunk_count=len(results),
            top_score=top_score,
            precision_at_k=precision_k,
            mrr=mrr,
            context_token_count=rag_ctx.token_count,
        )

        # Construct prompt with retrieved context
        if rag_ctx.formatted_text:
            augmented_prompt = f"Context Information:\n{rag_ctx.formatted_text}\n\nQuestion: {query}"
        else:
            augmented_prompt = query

        if chat_session is not None:
            chat_session.add_user_message(augmented_prompt)
            gen_res = None
            response_text = chat_session.generate_response(generator, config=config)
        else:
            gen_res = generator.generate(augmented_prompt, config=config)
            response_text = gen_res.generated_text

        return RAGResponse(
            query=query,
            response_text=response_text,
            rag_context=rag_ctx,
            generation_result=gen_res,
            metrics=metrics,
        )
