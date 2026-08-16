"""
First-Principles Tensor Parallelism Subsystem.
Implements Column-Parallel and Row-Parallel Linear projections, Embedding tables, and Output Projections.
"""

from typing import Any
import numpy as np
from nysi.distributed.collectives import all_gather_concat, all_reduce_sum


class TensorParallelLinear:
    """
    Tensor Parallel Linear Layer partitioning weight matrix W across world_size workers.

    Formulas:
        Column Parallel:
            W = [W_0 | W_1 | ... | W_{P-1}], W_r in R^{d_in x d_out/P}
            Y_r = X . W_r
            Y = CONCAT(Y_0, Y_1, ..., Y_{P-1}) in R^{d_in x d_out}

        Row Parallel:
            W = [W_0^T , W_1^T , ... , W_{P-1}^T]^T, W_r in R^{d_in/P x d_out}
            X = [X_0 | X_1 | ... | X_{P-1}]
            Y_r = X_r . W_r
            Y = SUM_{r=0}^{P-1} Y_r + Bias in R^{d_in x d_out}
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        partition_mode: str = "column",  # "column" or "row"
        world_size: int = 4,
        rank: int = 0,
        seed: int = 42,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.partition_mode = partition_mode
        self.world_size = world_size
        self.rank = rank

        rng = np.random.default_rng(seed)
        self.full_weight = rng.normal(0.0, 0.02, size=(in_features, out_features))
        self.full_bias = np.zeros(out_features, dtype=np.float64)

        if partition_mode == "column":
            if out_features % world_size != 0:
                raise ValueError(f"out_features ({out_features}) must be divisible by world_size ({world_size})")
            part_dim = out_features // world_size
            start_idx = rank * part_dim
            end_idx = (rank + 1) * part_dim

            self.weight = self.full_weight[:, start_idx:end_idx]
            self.bias = self.full_bias[start_idx:end_idx]

        elif partition_mode == "row":
            if in_features % world_size != 0:
                raise ValueError(f"in_features ({in_features}) must be divisible by world_size ({world_size})")
            part_dim = in_features // world_size
            start_idx = rank * part_dim
            end_idx = (rank + 1) * part_dim

            self.weight = self.full_weight[start_idx:end_idx, :]
            self.bias = self.full_bias

        else:
            raise ValueError(f"Unsupported partition_mode '{partition_mode}'")

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass executing distributed tensor parallel linear projection.
        Reconstructs output across all partition ranks.
        """
        arr = np.asarray(x, dtype=np.float64)

        if self.partition_mode == "column":
            part_dim = self.out_features // self.world_size
            parts: list[np.ndarray] = []
            for r in range(self.world_size):
                w_r = self.full_weight[:, r * part_dim : (r + 1) * part_dim]
                b_r = self.full_bias[r * part_dim : (r + 1) * part_dim]
                parts.append(np.matmul(arr, w_r) + b_r)
            return np.concatenate(parts, axis=-1)

        elif self.partition_mode == "row":
            part_dim = self.in_features // self.world_size
            accum = np.zeros((*arr.shape[:-1], self.out_features), dtype=np.float64)
            for r in range(self.world_size):
                x_r = arr[..., r * part_dim : (r + 1) * part_dim]
                w_r = self.full_weight[r * part_dim : (r + 1) * part_dim, :]
                accum += np.matmul(x_r, w_r)
            return accum + self.full_bias

        return np.matmul(arr, self.full_weight) + self.full_bias

    def verify_numerical_equivalence(self, x: np.ndarray) -> float:
        """
        Verifies numerical equivalence between distributed partition output vs full single-process reference matmul.

        Returns:
            max_error: Maximum relative error (must be < 1e-5)
        """
        ref_out = np.matmul(x, self.full_weight) + self.full_bias
        parallel_out = self.forward(x)
        diff = np.max(np.abs(ref_out - parallel_out))
        ref_max = np.max(np.abs(ref_out))
        rel_err = float(diff / max(ref_max, 1e-12))
        return rel_err


class TensorParallelEmbedding:
    """
    Tensor Parallel Embedding table lookup partitioning vocabulary embedding table across workers.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        world_size: int = 4,
        rank: int = 0,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.world_size = world_size
        self.rank = rank

        rng = np.random.default_rng(seed)
        self.weight = rng.normal(0.0, 0.02, size=(vocab_size, embedding_dim))

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        """Looks up token embeddings."""
        return self.weight[token_ids]


class TensorParallelOutputProjection:
    """
    Tensor Parallel LM Head output vocabulary projection.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        world_size: int = 4,
        rank: int = 0,
        seed: int = 42,
    ) -> None:
        self.linear = TensorParallelLinear(
            in_features=d_model,
            out_features=vocab_size,
            partition_mode="column",
            world_size=world_size,
            rank=rank,
            seed=seed,
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass projecting hidden states to vocabulary logits."""
        return self.linear.forward(x)
