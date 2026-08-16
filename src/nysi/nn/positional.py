"""
Positional Encodings (Sinusoidal, Learned, and Rotary RoPE) for injecting token sequence order awareness.
"""

import numpy as np
from nysi.nn.embeddings import Embedding
from nysi.nn.layers import Layer
from nysi.nn.tensor import Tensor


class SinusoidalPositionalEncoding(Layer):
    """
    Sinusoidal Positional Encoding (Vaswani et al., 2017):
        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Non-trainable fixed positional matrix added directly to token embeddings.
    """

    def __init__(self, embedding_dim: int, max_len: int = 2048) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")

        self.embedding_dim = embedding_dim
        self.max_len = max_len

        # Pre-compute static sinusoidal positional encoding matrix of shape (max_len, embedding_dim)
        position = np.arange(max_len, dtype=np.float64)[:, np.newaxis]
        div_term = np.exp(
            np.arange(0, embedding_dim, 2, dtype=np.float64) * (-np.log(10000.0) / embedding_dim)
        )

        pe = np.zeros((max_len, embedding_dim), dtype=np.float64)
        pe[:, 0::2] = np.sin(position * div_term)
        if embedding_dim % 2 == 1:
            pe[:, 1::2] = np.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = np.cos(position * div_term)

        self.pe: np.ndarray = pe

    def forward(self, input_data: np.ndarray, start_pos: int = 0) -> np.ndarray:
        """
        Forward pass adding positional encodings to token embedding input.

        Supports Shapes:
            2D: (sequence_length, embedding_dim)
            3D: (batch_size, sequence_length, embedding_dim)
        """
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        seq_len = x.shape[-2]
        emb_dim = x.shape[-1]

        if emb_dim != self.embedding_dim:
            raise ValueError(
                f"Input embedding dimension {emb_dim} does not match layer dimension {self.embedding_dim}"
            )

        if start_pos + seq_len > self.max_len:
            raise ValueError(
                f"Sequence position range [{start_pos}, {start_pos + seq_len}] exceeds maximum sequence length max_len={self.max_len}"
            )

        pe_slice = self.pe[start_pos : start_pos + seq_len]

        if x.ndim == 2:
            return x + pe_slice
        else:  # 3D (batch_size, seq_len, embedding_dim)
            return x + pe_slice[np.newaxis, :, :]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return np.asarray(grad_output, dtype=np.float64)

    def parameters(self) -> list[Tensor]:
        return []


class LearnedPositionalEncoding(Layer):
    """
    Learned Positional Encoding (GPT-2 / ViT style):
        Parameterizes a trainable lookup table P in R^(max_len x embedding_dim).
        Added to token embeddings during forward pass.
    """

    def __init__(self, max_len: int = 2048, embedding_dim: int = 512, seed: int | None = None) -> None:
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.pe_table = Embedding(num_embeddings=max_len, embedding_dim=embedding_dim, seed=seed)
        self.last_seq_len: int | None = None
        self.last_ndim: int | None = None

    def forward(self, input_data: np.ndarray, start_pos: int = 0) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        seq_len = x.shape[-2]
        emb_dim = x.shape[-1]

        if emb_dim != self.embedding_dim:
            raise ValueError(
                f"Input embedding dimension {emb_dim} does not match layer dimension {self.embedding_dim}"
            )

        if start_pos + seq_len > self.max_len:
            raise ValueError(
                f"Sequence position range [{start_pos}, {start_pos + seq_len}] exceeds max_len={self.max_len}"
            )

        self.last_seq_len = seq_len
        self.last_ndim = x.ndim

        pos_ids = np.arange(start_pos, start_pos + seq_len, dtype=np.int64)
        pos_embeddings = self.pe_table.forward(pos_ids)  # Shape: (seq_len, embedding_dim)

        if x.ndim == 2:
            return x + pos_embeddings
        else:
            return x + pos_embeddings[np.newaxis, :, :]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_seq_len is None or self.last_ndim is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad = np.asarray(grad_output, dtype=np.float64)

        if self.last_ndim == 3:
            pos_grad = np.sum(grad, axis=0)
        else:
            pos_grad = grad

        self.pe_table.backward(pos_grad)
        return grad

    def parameters(self) -> list[Tensor]:
        return self.pe_table.parameters()


class RotaryPositionalEmbedding(Layer):
    """
    Rotary Positional Embeddings (RoPE; Su et al., 2024 / Llama style):
        Rotates query and key vectors in dimension pairs using position-dependent rotation matrices.

    Formulas:
        theta_i = base ^ (-2i / d)
        m * theta_i in R^(max_len x d/2)
        [x1, x2] -> [x1 * cos(m*theta) - x2 * sin(m*theta), x1 * sin(m*theta) + x2 * cos(m*theta)]
    """

    def __init__(self, dim: int, max_len: int = 2048, base: float = 10000.0) -> None:
        if dim % 2 != 0:
            raise ValueError(f"RoPE dimension must be even, got {dim}")
        self.dim = dim
        self.max_len = max_len
        self.base = base

        # Precompute frequencies
        position = np.arange(max_len, dtype=np.float64)[:, np.newaxis]
        inv_freq = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        idx_theta = position * inv_freq  # Shape: (max_len, dim / 2)

        self.cos_cached = np.cos(idx_theta)  # Shape: (max_len, dim / 2)
        self.sin_cached = np.sin(idx_theta)  # Shape: (max_len, dim / 2)

    def forward(self, input_data: np.ndarray, start_pos: int = 0) -> np.ndarray:
        """
        Applies rotary embedding transformation to input query or key tensor.
        """
        x = np.asarray(input_data, dtype=np.float64)
        seq_len = x.shape[-2]

        if start_pos + seq_len > self.max_len:
            raise ValueError(f"Sequence range exceeds max_len={self.max_len}")

        cos = self.cos_cached[start_pos : start_pos + seq_len]
        sin = self.sin_cached[start_pos : start_pos + seq_len]

        if x.ndim == 3:
            cos = cos[np.newaxis, :, :]
            sin = sin[np.newaxis, :, :]
        elif x.ndim == 4:
            cos = cos[np.newaxis, np.newaxis, :, :]
            sin = sin[np.newaxis, np.newaxis, :, :]

        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos

        res = np.zeros_like(x)
        res[..., 0::2] = y1
        res[..., 1::2] = y2
        return res

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return np.asarray(grad_output, dtype=np.float64)

    def parameters(self) -> list[Tensor]:
        return []
