"""
Code Retrieval and Hybrid Ranking Subsystem.
"""

from dataclasses import dataclass
import re
import numpy as np
from nysi.codebase.chunker import CodeChunk
from nysi.codebase.index import CodeIndex, tokenize_code_identifier


@dataclass
class RankedCodeContext:
    """Represents a retrieved code chunk with score, rank, and explanation reason."""

    chunk: CodeChunk
    score: float
    rank: int
    reason: str


class CodeRetriever:
    """
    Code Retriever combining TF-IDF cosine similarity with exact symbol, identifier,
    and file path match boosting for deterministic code context retrieval.
    """

    def __init__(self, index: CodeIndex) -> None:
        self.index = index

    def retrieve(self, query: str, top_k: int = 5) -> list[RankedCodeContext]:
        """
        Retrieves top K code chunks relevant to the user query.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        if not self.index.chunks:
            return []

        # Ensure index TF-IDF matrix is built
        if self.index.tfidf_matrix is None or self.index.idf_vector is None:
            self.index.build_index()

        q_vec = self.index.query_vector(query)
        N = len(self.index.chunks)

        if q_vec is not None and self.index.tfidf_matrix is not None:
            # Cosine similarity matrix multiplication
            base_scores = np.matmul(self.index.tfidf_matrix, q_vec)
        else:
            base_scores = np.zeros(N, dtype=np.float64)

        query_tokens = set(tokenize_code_identifier(query))
        query_lower = query.lower()

        ranked_results: list[RankedCodeContext] = []

        for i, chunk in enumerate(self.index.chunks):
            score = float(base_scores[i])
            reasons: list[str] = []

            if score > 0:
                reasons.append(f"TF-IDF lexical similarity ({score:.4f})")

            # 1. Exact symbol match boosting
            if chunk.symbol_name:
                sym_lower = chunk.symbol_name.lower()
                if sym_lower in query_tokens or sym_lower in query_lower:
                    score += 0.5
                    reasons.append(f"Exact symbol match '{chunk.symbol_name}' (+0.50)")

            # 2. File path match boosting
            path_tokens = set(tokenize_code_identifier(chunk.file_path))
            matching_path_terms = query_tokens.intersection(path_tokens)
            if matching_path_terms:
                boost = 0.2 * len(matching_path_terms)
                score += boost
                reasons.append(f"Path match '{','.join(matching_path_terms)}' (+{boost:.2f})")

            # 3. Signature & docstring match boosting
            sig = chunk.metadata.get("signature", "").lower()
            if sig and any(t in sig for t in query_tokens if len(t) >= 3):
                score += 0.15
                reasons.append("Signature match (+0.15)")

            reason_str = "; ".join(reasons) if reasons else "Keyword match"
            ranked_results.append(
                RankedCodeContext(
                    chunk=chunk,
                    score=score,
                    rank=0,  # Filled after sorting
                    reason=reason_str,
                )
            )

        # Sort descending by score
        ranked_results.sort(key=lambda r: r.score, reverse=True)

        # Assign rank 1..top_k
        top_results = ranked_results[:top_k]
        for idx, res in enumerate(top_results, start=1):
            res.rank = idx

        return top_results
