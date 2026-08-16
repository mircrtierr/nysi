"""
16F — FlashAttention-style Blockwise Attention with Online Softmax Recurrence from first principles.
"""

from typing import Tuple
import numpy as np


class BlockwiseAttention:
    """
    FlashAttention-style Blockwise Attention implementing Online Softmax Recurrence:

    Formulas per Query Block i and Key/Value Block j:
        S_ij = (Q_i @ K_j^T) / sqrt(d_k)
        m_block = max(S_ij, axis=-1, keepdims=True)
        m_new = max(m_old, m_block)
        alpha = exp(m_old - m_new)
        beta  = exp(S_ij - m_new)
        l_new = alpha * l_old + sum(beta, axis=-1, keepdims=True)
        O_new = alpha * O_old + beta @ V_j
        O_final = O_new / l_new
    """

    @classmethod
    def naive_attention(
        cls,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        causal: bool = True,
        scale: float | None = None,
    ) -> np.ndarray:
        """Reference naive $O(S^2)$ attention calculation."""
        q = np.asarray(Q, dtype=np.float64)
        k = np.asarray(K, dtype=np.float64)
        v = np.asarray(V, dtype=np.float64)

        d_k = q.shape[-1]
        sc = scale if scale is not None else 1.0 / np.sqrt(d_k)

        scores = np.matmul(q, k.swapaxes(-2, -1)) * sc
        if causal:
            N_q = q.shape[-2]
            N_k = k.shape[-2]
            mask = np.triu(np.ones((N_q, N_k), dtype=bool), k=N_k - N_q + 1)
            scores = np.where(mask, -1e9, scores)

        scores_shifted = scores - np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores_shifted)
        weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        return np.matmul(weights, v)

    @classmethod
    def blockwise_attention(
        cls,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        query_block_size: int = 32,
        key_block_size: int = 32,
        causal: bool = True,
        scale: float | None = None,
    ) -> np.ndarray:
        """
        Blockwise attention using online softmax recurrence without materializing full $O(S^2)$ score matrix.
        """
        q = np.asarray(Q, dtype=np.float64)
        k = np.asarray(K, dtype=np.float64)
        v = np.asarray(V, dtype=np.float64)

        was_3d = (q.ndim == 3)
        if was_3d:
            q = q[np.newaxis, ...]
            k = k[np.newaxis, ...]
            v = v[np.newaxis, ...]

        B, H, N_q, d_k = q.shape
        _, _, N_k, _ = k.shape

        sc = scale if scale is not None else 1.0 / np.sqrt(d_k)

        O_out = np.zeros((B, H, N_q, d_k), dtype=np.float64)

        for i_start in range(0, N_q, query_block_size):
            i_end = min(N_q, i_start + query_block_size)
            q_blk = q[:, :, i_start:i_end, :]  # (B, H, Bq, d_k)
            Bq = q_blk.shape[2]

            # Running online softmax accumulators for query block i
            m_old = np.full((B, H, Bq, 1), -1e9, dtype=np.float64)
            l_old = np.zeros((B, H, Bq, 1), dtype=np.float64)
            o_acc = np.zeros((B, H, Bq, d_k), dtype=np.float64)

            for j_start in range(0, N_k, key_block_size):
                j_end = min(N_k, j_start + key_block_size)

                # Skip causal blocks that are completely masked
                if causal and j_start > (i_start + Bq - 1):
                    continue

                k_blk = k[:, :, j_start:j_end, :]  # (B, H, Bk, d_k)
                v_blk = v[:, :, j_start:j_end, :]  # (B, H, Bk, d_k)

                scores_blk = np.matmul(q_blk, k_blk.swapaxes(-2, -1)) * sc  # (B, H, Bq, Bk)

                if causal:
                    # Apply causal mask within block
                    row_idx = np.arange(i_start, i_end)[:, np.newaxis]
                    col_idx = np.arange(j_start, j_end)[np.newaxis, :]
                    mask_blk = (col_idx > row_idx)
                    scores_blk = np.where(mask_blk[np.newaxis, np.newaxis, :, :], -1e9, scores_blk)

                m_blk = np.max(scores_blk, axis=-1, keepdims=True)
                m_new = np.maximum(m_old, m_blk)

                alpha = np.exp(m_old - m_new)
                beta = np.exp(scores_blk - m_new)

                l_new = alpha * l_old + np.sum(beta, axis=-1, keepdims=True)
                o_acc = alpha * o_acc + np.matmul(beta, v_blk)

                m_old = m_new
                l_old = l_new

            # Normalize output for query block i
            O_out[:, :, i_start:i_end, :] = o_acc / np.maximum(l_old, 1e-12)

        return O_out[0] if was_3d else O_out
