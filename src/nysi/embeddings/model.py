"""
DenseEmbeddingModel implementing a lightweight CPU-friendly neural encoder for semantic vectors.
"""

from typing import Sequence
import numpy as np
from nysi.embeddings.config import EmbeddingConfig
from nysi.embeddings.pooling import cls_pooling, masked_mean_pooling, max_pooling, mean_pooling
from nysi.embeddings.tokenizer import EmbeddingTokenizer


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU non-linearity activation function."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


class DenseEmbeddingModel:
    """
    Scratch-built Research Dense Embedding Model in pure NumPy.
    Architecture:
        Token IDs [N]
           │
           ▼
     Token Embedding [N, d_emb]
           │
           ▼
    Contextual Linear Projection + GELU [N, d_hidden]
           │
           ▼
     Output Linear Projection [N, d_emb]
           │
           ▼
        Pooling (mean / masked_mean / max / cls) [d_emb]
           │
           ▼
     L2 Normalization [d_emb]
    """

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config if config is not None else EmbeddingConfig()
        rng = np.random.default_rng(self.config.seed)

        self.tokenizer = EmbeddingTokenizer(
            vocab_size=self.config.vocab_size,
            max_len=self.config.max_sequence_length,
        )

        # 1. Token Embedding matrix
        self.w_token = rng.normal(
            0.0, 0.02, size=(self.config.vocab_size, self.config.embedding_dim)
        )

        # 2. Contextual Projection W1, B1
        self.w1 = rng.normal(
            0.0, 0.02, size=(self.config.embedding_dim, self.config.hidden_dim)
        )
        self.b1 = np.zeros(self.config.hidden_dim, dtype=np.float64)

        # 3. Output Projection W2, B2
        self.w2 = rng.normal(
            0.0, 0.02, size=(self.config.hidden_dim, self.config.embedding_dim)
        )
        self.b2 = np.zeros(self.config.embedding_dim, dtype=np.float64)

    def train_on_corpus(self, texts: Sequence[str]) -> None:
        """Fits tokenizer vocabulary on corpus."""
        self.tokenizer.fit(texts)

    def forward(self, token_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Forward pass converting token_ids and mask into an L2-normalized dense embedding vector.
        """
        # Token embedding lookup: (N, D)
        e = self.w_token[token_ids]

        # W1 projection + GELU: (N, H)
        h = gelu(np.matmul(e, self.w1) + self.b1)

        # W2 projection: (N, D)
        out = np.matmul(h, self.w2) + self.b2

        # Pooling
        strat = self.config.pooling_strategy
        if strat == "masked_mean":
            pooled = masked_mean_pooling(out, mask)
        elif strat == "mean":
            pooled = mean_pooling(out, mask)
        elif strat == "max":
            pooled = max_pooling(out, mask)
        elif strat == "cls":
            pooled = cls_pooling(out)
        else:
            pooled = masked_mean_pooling(out, mask)

        # L2 Normalization
        if self.config.normalization:
            norm = np.linalg.norm(pooled)
            if norm > 0:
                pooled = pooled / norm

        return pooled

    def encode(self, text: str) -> np.ndarray:
        """Encodes single text string into 1D normalized dense vector."""
        token_ids, mask = self.tokenizer.encode(text)
        return self.forward(token_ids, mask)

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Encodes batch of text strings into 2D array of shape (B, d_emb)."""
        vecs: list[np.ndarray] = []
        for t in texts:
            vecs.append(self.encode(t))
        return np.stack(vecs, axis=0)
