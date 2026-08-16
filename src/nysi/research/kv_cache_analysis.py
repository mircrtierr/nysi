"""
16E — KV Cache Memory Analysis & Benchmark Tool.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any


@dataclass
class KVCacheVariantMetrics:
    variant_name: str
    num_query_heads: int
    num_kv_heads: int
    group_size: int
    memory_bytes: int
    memory_mb: float
    reduction_ratio: float
    percentage_reduction: float
    memory_per_token_bytes: float
    max_context_in_512mb: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KVCacheAnalyzer:
    """
    Analyzes theoretical KV-cache memory requirements for MHA, GQA, and MQA layouts.
    """

    @classmethod
    def analyze_memory(
        cls,
        num_layers: int = 12,
        seq_len: int = 2048,
        num_query_heads: int = 16,
        head_dim: int = 64,
        bytes_per_elem: int = 4,  # FP32 = 4, FP16/INT8 = 2/1
    ) -> list[KVCacheVariantMetrics]:
        """
        Calculates memory metrics for MHA (H_kv=H_q), GQA (H_kv=4), and MQA (H_kv=1).
        """
        variants = [
            ("MHA", num_query_heads),
            ("GQA-4", max(1, num_query_heads // 4)),
            ("MQA", 1),
        ]

        mha_bytes = 2 * num_layers * num_query_heads * seq_len * head_dim * bytes_per_elem

        results: list[KVCacheVariantMetrics] = []
        for name, kv_heads in variants:
            m_bytes = 2 * num_layers * kv_heads * seq_len * head_dim * bytes_per_elem
            m_mb = round(m_bytes / (1024.0 * 1024.0), 2)
            ratio = round(mha_bytes / float(m_bytes), 2)
            pct_red = round((1.0 - m_bytes / float(mha_bytes)) * 100.0, 1)

            mem_per_tok = 2 * num_layers * kv_heads * head_dim * bytes_per_elem
            budget_512mb = (512 * 1024 * 1024) // max(1, mem_per_tok)

            results.append(
                KVCacheVariantMetrics(
                    variant_name=name,
                    num_query_heads=num_query_heads,
                    num_kv_heads=kv_heads,
                    group_size=num_query_heads // kv_heads,
                    memory_bytes=m_bytes,
                    memory_mb=m_mb,
                    reduction_ratio=ratio,
                    percentage_reduction=pct_red,
                    memory_per_token_bytes=float(mem_per_tok),
                    max_context_in_512mb=budget_512mb,
                )
            )

        return results

    @classmethod
    def to_json(cls) -> str:
        res = [m.to_dict() for m in cls.analyze_memory()]
        return json.dumps(res, indent=2)
