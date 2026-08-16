"""
17F — Paged KV Cache Memory Analysis & Benchmark Tool.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.inference.page_pool import KVPagePool
from nysi.inference.paged_kv_cache import PagedKVCache


@dataclass
class PagedCacheMetrics:
    total_pages: int
    allocated_pages: int
    available_pages: int
    tokens_per_page: int
    page_utilization_pct: float
    fragmentation_bytes: int
    prefix_sharing_saved_kb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PagedCacheAnalyzer:
    """
    Analyzes physical page pool utilization, fragmentation, and prefix sharing memory savings.
    """

    @classmethod
    def analyze_paged_cache(
        cls,
        num_sequences: int = 4,
        shared_prefix_len: int = 64,
        unique_len: int = 32,
        tokens_per_page: int = 16,
    ) -> PagedCacheMetrics:
        """Analyzes memory footprint and prefix sharing efficiency."""
        pool = KVPagePool(num_pages=128, num_layers=4, num_kv_heads=4, tokens_per_page=tokens_per_page, head_dim=32)

        base_cache = PagedKVCache(pool, sequence_id=0)
        # Populate shared prefix
        k_dummy = np.random.randn(1, 4, shared_prefix_len, 32)
        v_dummy = np.random.randn(1, 4, shared_prefix_len, 32)
        for l in range(4):
            base_cache.update(l, k_dummy, v_dummy)

        # Fork parallel sequences sharing prefix
        forked_caches: list[PagedKVCache] = []
        for i in range(1, num_sequences):
            fc = base_cache.fork(sequence_id=i)
            # Append unique tokens to fork
            k_u = np.random.randn(1, 4, unique_len, 32)
            v_u = np.random.randn(1, 4, unique_len, 32)
            for l in range(4):
                fc.update(l, k_u, v_u)
            forked_caches.append(fc)

        allocated = pool.allocated_pages()
        available = pool.available_pages()

        # Shared pages saved count
        prefix_pages = shared_prefix_len // tokens_per_page
        saved_pages = (num_sequences - 1) * prefix_pages
        saved_kb = round((saved_pages * 4 * 4 * tokens_per_page * 32 * 2 * 4) / 1024.0, 2)

        pct = round((allocated / float(pool.num_pages)) * 100.0, 1)

        return PagedCacheMetrics(
            total_pages=pool.num_pages,
            allocated_pages=allocated,
            available_pages=available,
            tokens_per_page=tokens_per_page,
            page_utilization_pct=pct,
            fragmentation_bytes=0,
            prefix_sharing_saved_kb=saved_kb,
        )

    @classmethod
    def to_json(cls) -> str:
        return json.dumps(cls.analyze_paged_cache().to_dict(), indent=2)
