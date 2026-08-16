"""
17G — Physical KV Page Pool Allocator for Paged KV Cache.
"""

from typing import List, Tuple
import numpy as np


class KVPagePool:
    """
    Fixed-size physical KV Page Pool manager with deterministic free-list allocator.

    Page Storage Shape per Page:
        K_page: (num_layers, num_kv_heads, tokens_per_page, head_dim)
        V_page: (num_layers, num_kv_heads, tokens_per_page, head_dim)
    """

    def __init__(
        self,
        num_pages: int = 128,
        num_layers: int = 4,
        num_kv_heads: int = 4,
        tokens_per_page: int = 16,
        head_dim: int = 64,
    ) -> None:
        if num_pages <= 0:
            raise ValueError(f"num_pages must be positive, got {num_pages}")
        if tokens_per_page <= 0:
            raise ValueError(f"tokens_per_page must be positive, got {tokens_per_page}")

        self.num_pages = num_pages
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.tokens_per_page = tokens_per_page
        self.head_dim = head_dim

        # Preallocate contiguous page memory arrays
        self.k_pages = np.zeros(
            (num_pages, num_layers, num_kv_heads, tokens_per_page, head_dim), dtype=np.float64
        )
        self.v_pages = np.zeros(
            (num_pages, num_layers, num_kv_heads, tokens_per_page, head_dim), dtype=np.float64
        )

        self.free_list: list[int] = list(range(num_pages))
        self.ref_counts: dict[int, int] = {i: 0 for i in range(num_pages)}

    def allocate_page(self) -> int:
        """Allocates a free physical page ID from pool."""
        if not self.free_list:
            raise RuntimeError("KVPagePool Out of Memory: No free physical pages remaining.")
        page_id = self.free_list.pop(0)
        self.ref_counts[page_id] = 1
        return page_id

    def free_page(self, page_id: int) -> None:
        """Decrements reference count and returns page to free list if ref_count reaches 0."""
        if not (0 <= page_id < self.num_pages):
            raise IndexError(f"page_id {page_id} out of bounds [0, {self.num_pages})")

        if self.ref_counts[page_id] > 0:
            self.ref_counts[page_id] -= 1
            if self.ref_counts[page_id] == 0:
                self.k_pages[page_id].fill(0.0)
                self.v_pages[page_id].fill(0.0)
                self.free_list.append(page_id)

    def retain_page(self, page_id: int) -> None:
        """Increments reference count for sequence prefix sharing."""
        if not (0 <= page_id < self.num_pages):
            raise IndexError(f"page_id {page_id} out of bounds [0, {self.num_pages})")
        self.ref_counts[page_id] += 1

    def get_page(self, page_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (K, V) arrays for physical page_id."""
        if not (0 <= page_id < self.num_pages):
            raise IndexError(f"page_id {page_id} out of bounds [0, {self.num_pages})")
        return self.k_pages[page_id], self.v_pages[page_id]

    def available_pages(self) -> int:
        """Returns count of remaining unallocated pages."""
        return len(self.free_list)

    def allocated_pages(self) -> int:
        """Returns count of active allocated pages."""
        return self.num_pages - len(self.free_list)

    def reset(self) -> None:
        """Resets all page allocations and references."""
        self.k_pages.fill(0.0)
        self.v_pages.fill(0.0)
        self.free_list = list(range(self.num_pages))
        self.ref_counts = {i: 0 for i in range(self.num_pages)}
