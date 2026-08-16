"""
Pooling strategies for aggregating sequence token representations into fixed-size dense vectors.
"""

import numpy as np


def mean_pooling(embeddings: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Computes mean pooling over sequence length dimension."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if mask is not None:
        return masked_mean_pooling(arr, mask)
    return np.mean(arr, axis=-2)


def masked_mean_pooling(embeddings: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Computes mean pooling over valid (non-padded) token embeddings using attention mask.
    Supports 2D (seq_len, dim) and 3D (batch, seq_len, dim) inputs.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)

    if emb.ndim == 2:
        # (N, D), mask (N,)
        mask_expanded = np.expand_dims(m, axis=-1)  # (N, 1)
        sum_emb = np.sum(emb * mask_expanded, axis=0)
        sum_mask = max(np.sum(m), 1e-12)
        return sum_emb / sum_mask
    elif emb.ndim == 3:
        # (B, N, D), mask (B, N)
        mask_expanded = np.expand_dims(m, axis=-1)  # (B, N, 1)
        sum_emb = np.sum(emb * mask_expanded, axis=1)  # (B, D)
        sum_mask = np.maximum(np.sum(m, axis=1, keepdims=True), 1e-12)  # (B, 1)
        return sum_emb / sum_mask
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got shape {emb.shape}")


def max_pooling(embeddings: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Computes element-wise max pooling over sequence length dimension."""
    emb = np.asarray(embeddings, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=np.float64)
        if emb.ndim == 2:
            emb = emb.copy()
            emb[m == 0] = -1e9
        elif emb.ndim == 3:
            emb = emb.copy()
            emb[m == 0] = -1e9

    return np.max(emb, axis=-2)


def cls_pooling(embeddings: np.ndarray) -> np.ndarray:
    """Extracts first token (<CLS>) vector along sequence dimension."""
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim == 2:
        return emb[0]
    elif emb.ndim == 3:
        return emb[:, 0, :]
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got shape {emb.shape}")
