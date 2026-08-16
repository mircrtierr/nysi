"""
17R — MoE Benchmark comparing Dense vs Top-1 vs Top-2 Sparse MoE.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig


@dataclass
class MoEBenchmarkResult:
    config_name: str
    num_experts: int
    top_k: int
    total_parameters: int
    active_parameters_per_token: int
    expert_utilization_pct: float
    routing_entropy: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MoEBenchmark:
    """
    Benchmarks parameter scaling vs active compute for Dense, Top-1 MoE, and Top-2 MoE.
    """

    @classmethod
    def run_benchmark(cls) -> list[MoEBenchmarkResult]:
        """Runs comparative MoE parameter and utilization benchmarks."""
        configs = [
            ("Dense FFN Baseline", 1, 1),
            ("MoE Top-1 (8 Experts)", 8, 1),
            ("MoE Top-2 (8 Experts)", 8, 2),
        ]

        results: list[MoEBenchmarkResult] = []
        for name, n_exp, k in configs:
            cfg = MoEConfig(d_model=32, d_ff=128, num_experts=n_exp, top_k=k)
            moe = SparseMoELayer(cfg, seed=42)

            # Perform dummy forward to inspect routing
            x = np.random.randn(1, 16, 32)
            moe.forward(x)

            res = moe.last_routing
            util = float(np.mean(res.expert_utilization)) * 100.0 if res else 100.0
            entropy = res.routing_entropy if res else 0.0

            results.append(
                MoEBenchmarkResult(
                    config_name=name,
                    num_experts=n_exp,
                    top_k=k,
                    total_parameters=moe.parameter_count(),
                    active_parameters_per_token=moe.active_parameter_count(),
                    expert_utilization_pct=round(util, 1),
                    routing_entropy=round(entropy, 3),
                )
            )

        return results

    @classmethod
    def to_json(cls) -> str:
        return json.dumps([r.to_dict() for r in cls.run_benchmark()], indent=2)
