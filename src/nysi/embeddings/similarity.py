"""
Vector Similarity Metrics: Cosine Similarity, Dot Product, and Euclidean Distance.
"""

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float | np.ndarray:
    """
    Computes Cosine Similarity between vector a and vector/matrix b.

    Formula:
        cos(a, b) = (a . b^T) / (||a|| * ||b||)
    """
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)

    norm_a = np.linalg.norm(vec_a, axis=-1, keepdims=True)
    norm_b = np.linalg.norm(vec_b, axis=-1, keepdims=True)

    norm_a = np.maximum(norm_a, 1e-12)
    norm_b = np.maximum(norm_b, 1e-12)

    a_norm = vec_a / norm_a
    b_norm = vec_b / norm_b

    if vec_a.ndim == 1 and vec_b.ndim == 1:
        return float(np.dot(a_norm, b_norm))
    elif vec_a.ndim == 1 and vec_b.ndim == 2:
        return np.dot(vec_b, a_norm)
    elif vec_a.ndim == 2 and vec_b.ndim == 2:
        return np.matmul(vec_a / norm_a, (vec_b / norm_b).T)

    return float(np.squeeze(np.matmul(a_norm, b_norm.T)))


def dot_product_similarity(a: np.ndarray, b: np.ndarray) -> float | np.ndarray:
    """Computes Dot-Product Similarity between vector a and vector/matrix b."""
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)

    if vec_a.ndim == 1 and vec_b.ndim == 1:
        return float(np.dot(vec_a, vec_b))
    elif vec_a.ndim == 1 and vec_b.ndim == 2:
        return np.dot(vec_b, vec_a)
    return np.matmul(vec_a, vec_b.T)


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float | np.ndarray:
    """Computes Euclidean Distance ||a - b||_2."""
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)

    if vec_a.ndim == 1 and vec_b.ndim == 1:
        return float(np.linalg.norm(vec_a - vec_b))
    elif vec_a.ndim == 1 and vec_b.ndim == 2:
        return np.linalg.norm(vec_b - vec_a, axis=1)
    return np.linalg.norm(vec_a[:, None, :] - vec_b[None, :, :], axis=-1)
