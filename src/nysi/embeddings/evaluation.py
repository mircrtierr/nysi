"""
Embedding Model Evaluation Suite measuring Recall@K, Precision@K, MRR, and Retrieval Latency.
"""

from dataclasses import dataclass
import time
from typing import Sequence
from nysi.embeddings.index import SemanticIndex
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.rag.document import Document


@dataclass
class EmbeddingEvaluationMetrics:
    """Consolidated evaluation metrics comparing retrieval performance across modes."""

    mode: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    retrieval_latency_ms: float
    avg_cosine_similarity: float


def evaluate_embedding_model(
    model: DenseEmbeddingModel,
    queries: Sequence[str],
    corpus_docs: Sequence[Document],
    ground_truth: dict[str, str],
    top_k: int = 3,
    mode: str = "hybrid",
) -> EmbeddingEvaluationMetrics:
    """
    Evaluates retrieval performance across queries and ground-truth document mappings.
    """
    from nysi.rag.pipeline import RAGPipeline

    pipeline = RAGPipeline(embedding_model=model)
    pipeline.ingest_documents(corpus_docs)

    hits = 0
    total_queries = len(queries)
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    cos_sims: list[float] = []

    for q in queries:
        target_doc_id = ground_truth.get(q)
        t0 = time.time()
        results = pipeline.retriever.retrieve(q, top_k=top_k, mode=mode)
        elapsed_ms = (time.time() - t0) * 1000.0
        latencies.append(elapsed_ms)

        found = False
        for r in results:
            cos_sims.append(r.score)
            if target_doc_id and (r.chunk.doc_id == target_doc_id or target_doc_id in r.chunk.content):
                if not found:
                    hits += 1
                    reciprocal_ranks.append(1.0 / r.rank)
                    found = True

        if not found:
            reciprocal_ranks.append(0.0)

    recall = hits / float(total_queries) if total_queries > 0 else 0.0
    precision = hits / float(total_queries * top_k) if total_queries > 0 else 0.0
    mrr = float(sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
    avg_lat = float(sum(latencies) / len(latencies)) if latencies else 0.0
    avg_sim = float(sum(cos_sims) / len(cos_sims)) if cos_sims else 0.0

    return EmbeddingEvaluationMetrics(
        mode=mode,
        recall_at_k=recall,
        precision_at_k=precision,
        mrr=mrr,
        retrieval_latency_ms=avg_lat,
        avg_cosine_similarity=avg_sim,
    )
