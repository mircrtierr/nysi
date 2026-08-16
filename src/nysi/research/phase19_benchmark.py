"""
19W — Phase 19 Master Research Benchmark.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.state_space import StateSpaceModel
from nysi.research.architecture_alternatives import ArchitectureAlternativesComparison
from nysi.research.moe_quantization_analysis import MoEQuantizationAnalyzer
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.research.rlaif_benchmark import RLAIFBenchmark
from nysi.research.ssm_benchmark import SSMAttentionBenchmark
from nysi.research.ssm_correctness import SSMCorrectnessVerifier


@dataclass
class Phase19BenchmarkReport:
    ssm_correctness: dict[str, Any]
    transformer_vs_ssm: list[dict[str, Any]]
    moe_quantization_analysis: list[dict[str, Any]]
    rlaif_alignment_benchmark: list[dict[str, Any]]
    architecture_comparison: list[dict[str, Any]]
    reproducibility_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Phase19MasterBenchmark:
    """
    Master Benchmarking Suite for Phase 19 combining SSMs, Quantized MoE, RLAIF, and Architecture Alternatives.
    """

    @classmethod
    def run_all(cls) -> Phase19BenchmarkReport:
        """Executes full Phase 19 master benchmark suite."""
        ssm = StateSpaceModel()
        correctness = SSMCorrectnessVerifier.verify_all(ssm).to_dict()

        ssm_bench = [s.to_dict() for s in SSMAttentionBenchmark.run_benchmark(seq_lengths=[32, 64])]

        np.random.seed(42)
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(1, 4, 16)
        moe_quant = [q.to_dict() for q in MoEQuantizationAnalyzer.analyze_moe(moe, x)]

        rlaif_bench = [r.to_dict() for r in RLAIFBenchmark.run_benchmark()]
        arch_comp = [a.to_dict() for a in ArchitectureAlternativesComparison.evaluate_all()]

        fp = ReproducibilityFramework.generate_fingerprint(seed=42).source_hash

        return Phase19BenchmarkReport(
            ssm_correctness=correctness,
            transformer_vs_ssm=ssm_bench,
            moe_quantization_analysis=moe_quant,
            rlaif_alignment_benchmark=rlaif_bench,
            architecture_comparison=arch_comp,
            reproducibility_fingerprint=fp,
        )

    @classmethod
    def to_json(cls) -> str:
        return json.dumps(cls.run_all().to_dict(), indent=2)
