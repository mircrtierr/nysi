"""
16H — Attention Benchmark comparing Naive vs Blockwise FlashAttention-style attention.
"""

from dataclasses import asdict, dataclass
import json
import time
from typing import Any
import numpy as np
from nysi.nn.flash_attention import BlockwiseAttention


@dataclass
class AttentionBenchmarkResult:
    method: str
    seq_len: int
    head_dim: int
    latency_ms: float
    tok_per_sec: float
    working_memory_kb: float
    max_error_vs_ref: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AttentionBenchmark:
    """
    Benchmarks Naive vs Blockwise FlashAttention-style attention engines.
    """

    @classmethod
    def run_benchmark(
        cls,
        seq_len: int = 128,
        head_dim: int = 64,
        block_size: int = 32,
        seed: int = 42,
    ) -> list[AttentionBenchmarkResult]:
        """Runs latency, throughput, and working memory benchmarks."""
        np.random.seed(seed)
        B, H, N, D = 1, 4, seq_len, head_dim

        Q = np.random.randn(B, H, N, D)
        K = np.random.randn(B, H, N, D)
        V = np.random.randn(B, H, N, D)

        # Naive Benchmark
        t0 = time.time()
        ref_out = BlockwiseAttention.naive_attention(Q, K, V, causal=True)
        naive_time = max(time.time() - t0, 1e-6)

        # Blockwise Benchmark
        t1 = time.time()
        blk_out = BlockwiseAttention.blockwise_attention(
            Q, K, V, query_block_size=block_size, key_block_size=block_size, causal=True
        )
        blk_time = max(time.time() - t1, 1e-6)

        err = float(np.max(np.abs(ref_out - blk_out)))

        naive_mem_kb = (B * H * N * N * 8) / 1024.0
        blk_mem_kb = (B * H * block_size * block_size * 8) / 1024.0

        res = [
            AttentionBenchmarkResult(
                method="Naive Attention O(S^2)",
                seq_len=N,
                head_dim=D,
                latency_ms=round(naive_time * 1000.0, 2),
                tok_per_sec=round(N / naive_time, 1),
                working_memory_kb=round(naive_mem_kb, 2),
                max_error_vs_ref=0.0,
            ),
            AttentionBenchmarkResult(
                method=f"Blockwise Online Softmax (B={block_size})",
                seq_len=N,
                head_dim=D,
                latency_ms=round(blk_time * 1000.0, 2),
                tok_per_sec=round(N / blk_time, 1),
                working_memory_kb=round(blk_mem_kb, 2),
                max_error_vs_ref=round(err, 6),
            ),
        ]
        return res

    @classmethod
    def to_json(cls) -> str:
        res = [r.to_dict() for r in cls.run_benchmark()]
        return json.dumps(res, indent=2)
