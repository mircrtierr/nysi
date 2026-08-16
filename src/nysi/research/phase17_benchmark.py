"""
17U — Phase 17 Master Research Benchmark.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.research.alignment_benchmark import AlignmentBenchmark
from nysi.research.moe_benchmark import MoEBenchmark
from nysi.research.paged_cache_benchmark import PagedKVBenchmark
from nysi.research.reproducibility import ReproducibilityFramework


@dataclass
class Phase17BenchmarkReport:
    moe: list[dict[str, Any]]
    paged_cache: list[dict[str, Any]]
    alignment: list[dict[str, Any]]
    reproducibility_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Phase17MasterBenchmark:
    """
    Master Benchmarking Suite for Phase 17 combining MoE, Paged KV Cache, and Alignment benchmarks.
    """

    @classmethod
    def run_all(cls) -> Phase17BenchmarkReport:
        """Executes full Phase 17 master benchmark suite."""
        moe_res = [m.to_dict() for m in MoEBenchmark.run_benchmark()]
        cache_res = [c.to_dict() for c in PagedKVBenchmark.run_benchmark()]
        align_res = [a.to_dict() for a in AlignmentBenchmark.run_benchmark()]
        fp = ReproducibilityFramework.generate_fingerprint(seed=42).source_hash

        return Phase17BenchmarkReport(
            moe=moe_res,
            paged_cache=cache_res,
            alignment=align_res,
            reproducibility_fingerprint=fp,
        )

    @classmethod
    def to_json(cls) -> str:
        return json.dumps(cls.run_all().to_dict(), indent=2)
