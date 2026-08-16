"""
Semantic Vector Index for storing and searching dense embedding representations using pure NumPy.
"""

from dataclasses import dataclass, field
import json
import os
from typing import Any, Sequence
import numpy as np


@dataclass
class VectorRecord:
    """Entry stored within SemanticIndex."""

    doc_id: str
    embedding: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class SemanticIndex:
    """
    Pure NumPy Dense Vector Index for cosine similarity search.
    Zero FAISS or external vector database dependencies required.
    """

    def __init__(self) -> None:
        self.records: dict[str, VectorRecord] = {}

    def add(
        self,
        document_id: str,
        embedding: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Adds or updates document vector in the index."""
        vec = np.asarray(embedding, dtype=np.float64).flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        self.records[document_id] = VectorRecord(
            doc_id=document_id,
            embedding=vec,
            metadata=metadata or {},
        )

    def remove(self, document_id: str) -> bool:
        """Removes a document vector by ID."""
        if document_id in self.records:
            del self.records[document_id]
            return True
        return False

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """
        Searches index for top-k vectors nearest to query_embedding using cosine similarity.

        Returns:
            list of (doc_id, score, metadata) tuples
        """
        if not self.records or top_k <= 0:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float64).flatten()
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        doc_ids: list[str] = []
        matrix_rows: list[np.ndarray] = []

        for doc_id, rec in self.records.items():
            doc_ids.append(doc_id)
            matrix_rows.append(rec.embedding)

        matrix = np.stack(matrix_rows, axis=0)  # Shape: (N, D)
        scores = np.matmul(matrix, q_vec)  # Shape: (N,)

        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results: list[tuple[str, float, dict[str, Any]]] = []
        for idx in ranked_indices:
            d_id = doc_ids[idx]
            sc = float(scores[idx])
            meta = self.records[d_id].metadata
            results.append((d_id, sc, meta))

        return results

    def save(self, filepath: str) -> None:
        """Saves vector index payload to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = []
        for doc_id, rec in self.records.items():
            data.append(
                {
                    "doc_id": doc_id,
                    "embedding": rec.embedding.tolist(),
                    "metadata": rec.metadata,
                }
            )
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str) -> None:
        """Loads vector index payload from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.records = {}
        for item in data:
            doc_id = item["doc_id"]
            emb = np.array(item["embedding"], dtype=np.float64)
            self.records[doc_id] = VectorRecord(
                doc_id=doc_id,
                embedding=emb,
                metadata=item.get("metadata", {}),
            )
