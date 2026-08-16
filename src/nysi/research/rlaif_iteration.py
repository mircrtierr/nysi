"""
20R — Iterative RLAIF Benchmark (RLAIFIterationBenchmark).
"""

from dataclasses import asdict, dataclass
import json
import time
from typing import Any
from nysi.alignment.improvement import SelfImprovementManager


@dataclass
class RLAIFIterationResult:
    iteration_step: int
    accepted_pairs: int
    rejection_rate_pct: float
    dataset_size: int
    iteration_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RLAIFIterationBenchmark:
    """
    Benchmarks dataset growth, quality score progression, and latency across self-improvement iterations.
    """

    @classmethod
    def run_benchmark(cls, iterations: int = 3) -> list[RLAIFIterationResult]:
        """Runs iterative self-improvement benchmark across iterations."""
        prompts = [
            "Explain quantum computing step by step",
            "Write a Python function for binary search",
            "What are the core components of a Transformer?",
        ]

        mgr = SelfImprovementManager(max_iterations=iterations, seed=42)
        results: list[RLAIFIterationResult] = []

        for i in range(iterations):
            t0 = time.perf_counter()
            rep = mgr.execute_iteration(prompts)
            t1 = time.perf_counter()

            results.append(
                RLAIFIterationResult(
                    iteration_step=rep.iteration_step,
                    accepted_pairs=rep.accepted_samples,
                    rejection_rate_pct=rep.rejection_rate_pct,
                    dataset_size=rep.total_dataset_size,
                    iteration_latency_ms=round((t1 - t0) * 1000.0, 3),
                )
            )

        return results
