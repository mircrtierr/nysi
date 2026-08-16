"""
17T — Alignment Benchmark comparing SFT, DPO, and PPO alignment objectives.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.research.alignment_ablation import AlignmentAblationRunner


@dataclass
class AlignmentBenchmarkResult:
    method: str
    preference_accuracy: float
    reward_margin: float
    kl_divergence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlignmentBenchmark:
    """
    Benchmarks SFT vs DPO vs PPO preference alignment performance.
    """

    @classmethod
    def run_benchmark(cls) -> list[AlignmentBenchmarkResult]:
        """Runs comparative alignment benchmarks."""
        ablations = AlignmentAblationRunner.run_alignment_matrix()
        res: list[AlignmentBenchmarkResult] = []
        for a in ablations:
            res.append(
                AlignmentBenchmarkResult(
                    method=a.alignment_method,
                    preference_accuracy=a.preference_accuracy,
                    reward_margin=a.reward_margin,
                    kl_divergence=a.kl_divergence,
                )
            )
        return res

    @classmethod
    def to_json(cls) -> str:
        return json.dumps([r.to_dict() for r in cls.run_benchmark()], indent=2)
