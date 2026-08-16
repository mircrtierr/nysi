"""
16Q — Phase 16 Master Research Benchmark.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.research.attention_benchmark import AttentionBenchmark
from nysi.research.kv_cache_analysis import KVCacheAnalyzer
from nysi.research.reasoning_ablation import ReasoningAblationRunner
from nysi.tokenizer.bpe import BPETokenizer


@dataclass
class Phase16BenchmarkReport:
    kv_cache_analysis: list[dict[str, Any]]
    attention_benchmark: list[dict[str, Any]]
    reasoning_ablation: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Phase16MasterBenchmark:
    """
    Master Benchmarking Suite for Phase 16 combining Attention, KV Cache, and Reasoning benchmarks.
    """

    @classmethod
    def run_all(cls, tokenizer: BPETokenizer) -> Phase16BenchmarkReport:
        """Executes full Phase 16 master benchmark suite."""
        kv_res = [m.to_dict() for m in KVCacheAnalyzer.analyze_memory()]
        att_res = [r.to_dict() for r in AttentionBenchmark.run_benchmark()]
        reas_res = [r.to_dict() for r in ReasoningAblationRunner.run_ablation(tokenizer)]

        return Phase16BenchmarkReport(
            kv_cache_analysis=kv_res,
            attention_benchmark=att_res,
            reasoning_ablation=reas_res,
        )

    @classmethod
    def to_json(cls, tokenizer: BPETokenizer) -> str:
        return json.dumps(cls.run_all(tokenizer).to_dict(), indent=2)
