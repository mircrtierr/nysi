"""
20F — Hybrid Transformer-SSM Benchmark (Pure Transformer vs Pure SSM vs Hybrid Block).
"""

from dataclasses import asdict, dataclass
import json
import time
from typing import Any
import numpy as np
from nysi.nn.gqa import GroupedQueryAttention
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.selective_ssm import SelectiveStateSpace
from nysi.nn.ssm_config import StateSpaceConfig


@dataclass
class HybridBenchmarkResult:
    architecture: str
    seq_len: int
    forward_latency_ms: float
    throughput_tok_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HybridBenchmark:
    """
    Runs comparative latency and throughput benchmarks for Pure Transformer, Pure SSM, and Hybrid Blocks.
    """

    @classmethod
    def run_benchmark(cls, seq_lengths: list[int] = (32, 64, 128)) -> list[HybridBenchmarkResult]:
        """Runs benchmarks across sequence lengths."""
        results: list[HybridBenchmarkResult] = []
        cfg_h = HybridConfig(d_model=16, d_state=16)
        cfg_s = StateSpaceConfig(d_model=16, d_state=16)

        models = [
            ("Pure Transformer MHA", GroupedQueryAttention(d_model=16, num_heads=2, num_kv_heads=2)),
            ("Pure Selective SSM", SelectiveStateSpace(cfg_s)),
            ("Hybrid Transformer-SSM Block", HybridBlock(cfg_h)),
        ]

        for name, model in models:
            for S in seq_lengths:
                np.random.seed(42)
                x = np.random.randn(1, S, 16)

                t0 = time.perf_counter()
                if hasattr(model, "forward"):
                    model.forward(x)
                else:
                    model(x)
                t1 = time.perf_counter()

                latency = (t1 - t0) * 1000.0
                throughput = S / max(t1 - t0, 1e-6)

                results.append(
                    HybridBenchmarkResult(
                        architecture=name,
                        seq_len=S,
                        forward_latency_ms=round(latency, 3),
                        throughput_tok_sec=round(throughput, 1),
                    )
                )

        return results
