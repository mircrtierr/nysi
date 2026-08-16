"""
20W — Phase 20 Master Research Benchmark.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.research.hybrid_benchmark import HybridBenchmark
from nysi.research.hybrid_correctness import HybridCorrectnessVerifier
from nysi.research.hybrid_moe_analysis import HybridMoEMemoryAnalyzer
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.research.rlaif_iteration import RLAIFIterationBenchmark


@dataclass
class Phase20BenchmarkReport:
    hybrid_correctness: dict[str, Any]
    hybrid_benchmark: list[dict[str, Any]]
    hybrid_moe_analysis: list[dict[str, Any]]
    rlaif_iteration_benchmark: list[dict[str, Any]]
    reproducibility_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Phase20MasterBenchmark:
    """
    Master Benchmarking Suite for Phase 20 combining Hybrid Block, Quantized MoE + SSM, and Iterative RLAIF.
    """

    @classmethod
    def run_all(cls) -> Phase20BenchmarkReport:
        """Executes full Phase 20 master benchmark suite."""
        cfg_h = HybridConfig(d_model=16, d_state=16)
        block = HybridBlock(cfg_h)
        correctness = HybridCorrectnessVerifier.verify_all(block, seq_len=16).to_dict()

        hybrid_bench = [h.to_dict() for h in HybridBenchmark.run_benchmark(seq_lengths=[32, 64])]

        np.random.seed(42)
        cfg_m = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg_m, seed=42)
        x = np.random.randn(1, 4, 16)
        moe_analysis = [m.to_dict() for m in HybridMoEMemoryAnalyzer.analyze_hybrid_moe(moe, x)]

        rlaif_iter = [r.to_dict() for r in RLAIFIterationBenchmark.run_benchmark(iterations=3)]

        fp = ReproducibilityFramework.generate_fingerprint(seed=42).source_hash

        return Phase20BenchmarkReport(
            hybrid_correctness=correctness,
            hybrid_benchmark=hybrid_bench,
            hybrid_moe_analysis=moe_analysis,
            rlaif_iteration_benchmark=rlaif_iter,
            reproducibility_fingerprint=fp,
        )

    @classmethod
    def to_json(cls) -> str:
        return json.dumps(cls.run_all().to_dict(), indent=2)
