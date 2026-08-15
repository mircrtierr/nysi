"""
Token Embedding layer mapping discrete integer token IDs to learned continuous dense vectors.
"""

from typing import Union
import numpy as np
from nysi.nn.layers import Layer
from nysi.nn.tensor import Tensor

ArrayLikeInt = Union[np.ndarray, list, int]


class Embedding(Layer):
    """
    Token Embedding Layer:
    Maps discrete integer token IDs to learned continuous dense vectors.

    Mathematical Formulation:
        For vocabulary size V (num_embeddings) and embedding dimension D (embedding_dim):
            E in R^(V x D)
        For token ID x_j in {0, ..., V-1}:
            Y[j] = E[x_j]

    Gradient Accumulation:
        Gradients for repeated token IDs in the input sequence accumulate in E.grad:
            grad(E[i]) = sum_{k: X[k] = i} (dL / dY[k])
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        seed: int | None = None,
    ) -> None:
        if num_embeddings <= 0:
            raise ValueError(f"num_embeddings must be positive, got {num_embeddings}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        rng = np.random.default_rng(seed)
        # Initialize embedding weights with standard normal distribution scaled by 1/sqrt(embedding_dim)
        std = 1.0 / np.sqrt(embedding_dim)
        weight_data = rng.normal(0.0, std, size=(num_embeddings, embedding_dim))

        self.weight = Tensor(weight_data, requires_grad=True)
        self.last_input: np.ndarray | None = None

    def forward(self, input_data: ArrayLikeInt) -> np.ndarray:
        """
        Forward pass looking up dense vector embeddings for input token IDs.

        Input Shapes Supported:
            1D: (sequence_length,)
            2D: (batch_size, sequence_length)

        Output Shapes:
            1D input -> (sequence_length, embedding_dim)
            2D input -> (batch_size, sequence_length, embedding_dim)
        """
        if isinstance(input_data, np.ndarray):
            if not np.issubdtype(input_data.dtype, np.integer):
                raise TypeError(f"Token IDs must be integers, got array of type {input_data.dtype}")
            token_ids = input_data.astype(np.int64)
        elif isinstance(input_data, (list, tuple)):
            # Validate element types
            flat = np.array(input_data)
            if not np.issubdtype(flat.dtype, np.integer):
                raise TypeError(f"Token IDs must be integers, got list containing {flat.dtype}")
            token_ids = flat.astype(np.int64)
        elif isinstance(input_data, (int, np.integer)):
            token_ids = np.array([input_data], dtype=np.int64)
        else:
            raise TypeError(f"Unsupported token ID input type: {type(input_data)}")

        # Validation: Check for invalid negative or out-of-range IDs
        if np.any(token_ids < 0):
            min_id = int(np.min(token_ids))
            raise ValueError(f"Invalid negative token ID found in input: {min_id}")
        if np.any(token_ids >= self.num_embeddings):
            max_id = int(np.max(token_ids))
            raise ValueError(
                f"Out-of-range token ID found: max ID {max_id} >= num_embeddings {self.num_embeddings}"
            )

        self.last_input = token_ids
        # Vectorized array indexing lookup E[X]
        return self.weight.data[token_ids]

    def backward(self, grad_output: np.ndarray) -> np.ndarray | None:
        """
        Backward pass accumulating gradients into self.weight.grad.
        Unbuffered in-place addition accumulates gradients for repeated token IDs.
        """
        if self.last_input is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad_output = np.asarray(grad_output, dtype=np.float64)

        if self.weight.grad is not None:
            flat_indices = self.last_input.ravel()
            flat_grads = grad_output.reshape(-1, self.embedding_dim)
            # In-place unbuffered accumulation for repeated token IDs
            np.add.at(self.weight.grad, flat_indices, flat_grads)

        # Integer token IDs are discrete and non-differentiable
        return None

    def parameters(self) -> list[Tensor]:
        return [self.weight]
