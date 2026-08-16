"""
Document Retriever executing Lexical TF-IDF, Dense Semantic, or Hybrid vector retrieval.
"""

from dataclasses import dataclass
from typing import Any
import numpy as np
from nysi.embeddings.index import SemanticIndex
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.rag.chunker import DocumentChunk
from nysi.rag.index import DocumentIndex, tokenize_text


@dataclass
class RetrievalResult:
    """Represents a retrieved document chunk with similarity score and rank."""

    chunk: DocumentChunk
    score: float
    rank: int
    matched_terms: list[str]


class Retriever:
    """
    Retriever performing Lexical (TF-IDF), Semantic (Dense Embeddings), or Hybrid Search.
    """

    def __init__(
        self,
        index: DocumentIndex,
        embedding_model: DenseEmbeddingModel | None = None,
        semantic_index: SemanticIndex | None = None,
    ) -> None:
        self.index = index
        self.embedding_model = embedding_model
        self.semantic_index = semantic_index

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        minimum_score: float = 0.0,
        mode: str = "lexical",  # "lexical", "semantic", or "hybrid"
        lexical_weight: float = 0.5,
        semantic_weight: float = 0.5,
    ) -> list[RetrievalResult]:
        """
        Retrieves top-k relevant document chunks using configured retrieval mode.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        if not self.index.chunks:
            return []

        # 1. Lexical Scoring (TF-IDF)
        lexical_scores = np.zeros(len(self.index.chunks), dtype=np.float64)
        if mode in ("lexical", "hybrid"):
            if self.index.tfidf_matrix is None or self.index.idf_vector is None:
                self.index.build_index()

            q_vec = self.index.query_vector(query)
            if q_vec is not None and self.index.tfidf_matrix is not None and self.index.tfidf_matrix.shape[1] > 0:
                lexical_scores = np.matmul(self.index.tfidf_matrix, q_vec)

        # 2. Semantic Scoring (Dense Vector Embedding)
        semantic_scores = np.zeros(len(self.index.chunks), dtype=np.float64)
        if mode in ("semantic", "hybrid") and self.embedding_model is not None and self.semantic_index is not None:
            q_emb = self.embedding_model.encode(query)
            sem_results = {
                doc_id: score
                for doc_id, score, meta in self.semantic_index.search(q_emb, top_k=len(self.index.chunks))
            }

            for i, chunk in enumerate(self.index.chunks):
                if chunk.chunk_id in sem_results:
                    semantic_scores[i] = sem_results[chunk.chunk_id]

        q_tokens = set(tokenize_text(query))
        candidates: list[tuple[float, DocumentChunk, list[str]]] = []

        for i, chunk in enumerate(self.index.chunks):
            if mode == "lexical":
                score = float(lexical_scores[i])
            elif mode == "semantic":
                score = float(semantic_scores[i])
            else:  # hybrid
                score = float(lexical_weight * lexical_scores[i] + semantic_weight * semantic_scores[i])

            chunk_tokens = set(tokenize_text(chunk.content))
            matches = sorted(q_tokens.intersection(chunk_tokens))

            # Additional exact term match boost
            if matches and mode in ("lexical", "hybrid"):
                score += 0.05 * len(matches)

            if score >= minimum_score:
                candidates.append((score, chunk, matches))

        candidates.sort(key=lambda x: x[0], reverse=True)

        results: list[RetrievalResult] = []
        seen_contents: set[str] = set()

        for rank, (score, chunk, matches) in enumerate(candidates, 1):
            if chunk.content in seen_contents:
                continue
            seen_contents.add(chunk.content)

            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                    matched_terms=matches,
                )
            )

            if len(results) >= top_k:
                break

        return results
