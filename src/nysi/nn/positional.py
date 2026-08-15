"""
Positional Encodings (Sinusoidal and Learned) for injecting token sequence order awareness.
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

    def forward(self, input_data: np.ndarray) -> np.ndarray:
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

        if seq_len > self.max_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds maximum sequence length max_len={self.max_len}"
            )

        if x.ndim == 2:
            return x + self.pe[:seq_len]
        else:  # 3D (batch_size, seq_len, embedding_dim)
            return x + self.pe[:seq_len][np.newaxis, :, :]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass: Static sinusoidal encodings have no trainable parameters.
        Gradient passes straight through to input: dL/dX = dL/dY.
        """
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

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        seq_len = x.shape[-2]
        emb_dim = x.shape[-1]

        if emb_dim != self.embedding_dim:
            raise ValueError(
                f"Input embedding dimension {emb_dim} does not match layer dimension {self.embedding_dim}"
            )

        if seq_len > self.max_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_len={self.max_len}"
            )

        self.last_seq_len = seq_len
        self.last_ndim = x.ndim

        pos_ids = np.arange(seq_len, dtype=np.int64)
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
            # Sum gradients across batch dimension for positional lookup table
            pos_grad = np.sum(grad, axis=0)
        else:
            pos_grad = grad

        self.pe_table.backward(pos_grad)
        return grad

    def parameters(self) -> list[Tensor]:
        return self.pe_table.parameters()
