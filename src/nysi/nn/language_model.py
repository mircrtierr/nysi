"""
Complete Transformer Language Model architecture implementation from first principles
with KV-cache and optional Weight Tying support.
"""

from typing import Any
import numpy as np
from nysi.nn.embeddings import Embedding
from nysi.nn.layers import Layer
from nysi.nn.lm_head import LanguageModelHead
from nysi.nn.positional import SinusoidalPositionalEncoding
from nysi.nn.tensor import Tensor
from nysi.nn.transformer_stack import TransformerStack


class TransformerLanguageModel(Layer):
    """
    Complete Transformer Language Model with KV-Cache and optional Weight Tying Support:

    Architecture Flow:
        Token IDs [B, N] or [N]
           │
           ▼
     Token Embedding [B, N, d_model]
           │
           ▼
    Sinusoidal Positional Encoding [B, N, d_model] (start_pos aware)
           │
           ▼
    TransformerStack (L Blocks + Final LN) [B, N, d_model] (with optional KV-Cache)
           │
           ▼
    LanguageModelHead (Vocabulary Projection) [B, N, vocab_size] (Optional weight tying: W_vocab = W_embedding^T)
           │
           ▼
      Vocabulary Logits [B, N, vocab_size]
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int | None = None,
        max_len: int = 512,
        causal: bool = True,
        tie_embeddings: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        default_d_ff = 4 * d_model
        resolved_d_ff = default_d_ff if d_ff is None else d_ff

        if resolved_d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {resolved_d_ff}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_ff = resolved_d_ff
        self.max_len = max_len
        self.causal = causal
        self.tie_embeddings = tie_embeddings

        seed_emb = seed if seed is None else seed
        seed_stack = seed if seed is None else seed + 100
        seed_head = seed if seed is None else seed + 200

        self.embedding = Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            seed=seed_emb,
        )
        self.positional = SinusoidalPositionalEncoding(
            embedding_dim=d_model,
            max_len=max_len,
        )
        self.stack = TransformerStack(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=resolved_d_ff,
            causal=causal,
            seed=seed_stack,
        )
        self.lm_head = LanguageModelHead(
            d_model=d_model,
            vocab_size=vocab_size,
            seed=seed_head,
        )

        if self.tie_embeddings:
            # Share parameter data array between embedding and head weight transpose
            self.sync_tied_weights()

    def sync_tied_weights(self) -> None:
        """Syncs tied weights from embedding matrix to vocabulary projection matrix."""
        if self.tie_embeddings:
            self.lm_head.proj.weights.data = self.embedding.weight.data.T

    def forward(
        self,
        input_data: np.ndarray,
        kv_cache: Any = None,
        use_cache: bool = False,
        start_pos: int = 0,
    ) -> np.ndarray:
        """
        Forward pass converting integer token IDs into vocabulary logits.
        """
        if self.tie_embeddings:
            self.sync_tied_weights()

        token_ids = np.asarray(input_data, dtype=int)
        if token_ids.ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D token IDs array, got {token_ids.ndim}D array of shape {token_ids.shape}")

        if np.any((token_ids < 0) | (token_ids >= self.vocab_size)):
            raise ValueError(
                f"Token IDs contain out-of-range values for vocab_size={self.vocab_size}"
            )

        seq_len = token_ids.shape[-1]
        if start_pos + seq_len > self.max_len:
            raise ValueError(
                f"Sequence position range [{start_pos}, {start_pos + seq_len}] exceeds max_len={self.max_len}"
            )

        # 1. Token Embedding lookup
        e = self.embedding.forward(token_ids)

        # 2. Sinusoidal Positional Encoding addition (start_pos aware)
        p = self.positional.forward(e, start_pos=start_pos)

        # 3. Transformer Stack (L Pre-LN Blocks + Final LN) with optional KV-cache
        h = self.stack.forward(p, kv_cache=kv_cache, use_cache=use_cache)

        # 4. Language Model Head vocabulary projection
        logits = self.lm_head.forward(h)

        return logits

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass propagating gradients through:
        LanguageModelHead -> TransformerStack -> Positional Encoding -> Token Embedding.
        Accumulates vocabulary projection gradients into embedding.weight.grad if weight tying is enabled.
        """
        grad_logits = np.asarray(grad_output, dtype=np.float64)
        grad_h = self.lm_head.backward(grad_logits)
        grad_p = self.stack.backward(grad_h)
        grad_e = self.positional.backward(grad_p)
        grad_tokens = self.embedding.backward(grad_e)

        if self.tie_embeddings:
            # Accumulate transposed projection gradient into embedding weight gradient
            head_weight_grad = self.lm_head.proj.weights.grad  # Shape: (d_model, vocab_size)
            if head_weight_grad is not None:
                if self.embedding.weight.grad is None:
                    self.embedding.weight.grad = head_weight_grad.T.copy()
                else:
                    self.embedding.weight.grad += head_weight_grad.T

        return grad_tokens

    def parameters(self) -> list[Tensor]:
        """Returns deterministic list of all trainable parameter Tensors without duplicates."""
        if self.tie_embeddings:
            # Exclude lm_head.proj.weights to prevent duplicate optimizer updates
            return (
                self.embedding.parameters()
                + self.stack.parameters()
                + [self.lm_head.proj.bias]
            )
        return (
            self.embedding.parameters()
            + self.stack.parameters()
            + self.lm_head.parameters()
        )

    def parameter_count(self) -> int:
        """Returns the exact total number of scalar trainable parameters in the model."""
        return sum(param.data.size for param in self.parameters())
