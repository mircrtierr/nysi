"""
Dense Semantic Embeddings Subsystem package.
"""

from nysi.embeddings.config import EmbeddingConfig
from nysi.embeddings.evaluation import evaluate_embedding_model
from nysi.embeddings.index import SemanticIndex
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.embeddings.pooling import cls_pooling, masked_mean_pooling, max_pooling, mean_pooling
from nysi.embeddings.similarity import cosine_similarity, dot_product_similarity, euclidean_distance
from nysi.embeddings.tokenizer import EmbeddingTokenizer

__all__ = [
    "EmbeddingConfig",
    "EmbeddingTokenizer",
    "mean_pooling",
    "masked_mean_pooling",
    "max_pooling",
    "cls_pooling",
    "cosine_similarity",
    "dot_product_similarity",
    "euclidean_distance",
    "DenseEmbeddingModel",
    "SemanticIndex",
    "evaluate_embedding_model",
]
