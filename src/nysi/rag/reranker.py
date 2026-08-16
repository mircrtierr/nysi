"""
Reranker providing secondary phrase-overlap and keyword match reranking.
"""

from typing import Sequence
from nysi.rag.retriever import RetrievalResult


class Reranker:
    """
    Reranks retrieved candidate chunks by exact phrase matches and term frequency.
    """

    @staticmethod
    def rerank(query: str, results: Sequence[RetrievalResult]) -> list[RetrievalResult]:
        """Reranks results using exact phrase and term coverage scoring."""
        if not results:
            return []

        query_lower = query.lower()
        reranked: list[tuple[float, RetrievalResult]] = []

        for r in results:
            boost = 0.0
            content_lower = r.chunk.content.lower()

            # Exact phrase match boost
            if query_lower in content_lower:
                boost += 0.2

            score = r.score + boost
            reranked.append((score, r))

        reranked.sort(key=lambda x: x[0], reverse=True)

        res_list: list[RetrievalResult] = []
        for rank, (score, r) in enumerate(reranked, 1):
            res_list.append(
                RetrievalResult(
                    chunk=r.chunk,
                    score=score,
                    rank=rank,
                    matched_terms=r.matched_terms,
                )
            )
        return res_list
