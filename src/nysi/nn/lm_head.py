"""
Language Model Head (Vocabulary Projection) implementation from first principles.
"""

import numpy as np
from nysi.nn.layers import Layer, Linear
from nysi.nn.tensor import Tensor


class LanguageModelHead(Layer):
    """
    Language Model Head (Vocabulary Projection):

    Projects continuous hidden states H into vocabulary logit space:
        logits = H * W_vocab + b_vocab

    Dimensions:
        Input H:     (N, d_model) or (B, N, d_model)
        Output Logits: (N, vocab_size) or (B, N, vocab_size)
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        seed: int | None = None,
    ) -> None:
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.proj = Linear(d_model, vocab_size, seed=seed)

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass projecting hidden states into vocabulary logits.

        Supports Shapes:
            2D: (sequence_length, d_model) -> Output: (sequence_length, vocab_size)
            3D: (batch_size, sequence_length, d_model) -> Output: (batch_size, sequence_length, vocab_size)
        """
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Input final dimension {x.shape[-1]} does not match d_model={self.d_model}"
            )

        logits = self.proj.forward(x)
        return logits

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass calculating W_vocab, b_vocab parameter gradients
        and returning upstream gradient w.r.t. hidden state input H.
        """
        grad_output = np.asarray(grad_output, dtype=np.float64)
        grad_h = self.proj.backward(grad_output)
        return grad_h

    def parameters(self) -> list[Tensor]:
        """Exposes trainable parameters W_vocab and b_vocab."""
        return self.proj.parameters()
