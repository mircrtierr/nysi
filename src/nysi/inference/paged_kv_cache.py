"""
17I & 17J — Paged KV Cache with Prefix Sharing and Copy-On-Write support.
"""

from typing import Tuple
import numpy as np
from nysi.inference.block_table import BlockTable
from nysi.inference.page_pool import KVPagePool


class PagedKVCache:
    """
    Paged Key-Value Cache supporting non-contiguous memory allocation,
    MHA / GQA / MQA head layouts, and Copy-on-Write sequence prefix sharing.
    """

    def __init__(
        self,
        page_pool: KVPagePool,
        sequence_id: int = 0,
    ) -> None:
        self.pool = page_pool
        self.sequence_id = sequence_id
        self.block_table = BlockTable(sequence_id=sequence_id)
        self.seq_len = 0

    @property
    def current_length(self) -> int:
        """Returns active sequence length."""
        return self.seq_len

    @property
    def page_count(self) -> int:
        """Returns count of pages allocated to this sequence."""
        return len(self.block_table.page_ids)

    def memory_bytes(self, bytes_per_elem: int = 4) -> int:
        """Calculates memory used by physical pages assigned to sequence."""
        return (
            len(self.block_table.page_ids)
            * self.pool.num_layers
            * self.pool.num_kv_heads
            * self.pool.tokens_per_page
            * self.pool.head_dim
            * 2
            * bytes_per_elem
        )

    def update(
        self,
        layer_idx: int,
        k_new: np.ndarray,
        v_new: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Appends new Key and Value projections into physical pages.
        """
        k_arr = np.asarray(k_new, dtype=np.float64)
        v_arr = np.asarray(v_new, dtype=np.float64)

        was_3d = (k_arr.ndim == 3)
        if was_3d:
            k_arr = k_arr[np.newaxis, ...]
            v_arr = v_arr[np.newaxis, ...]

        B, H, N_new, D = k_arr.shape

        for i in range(N_new):
            pos = self.seq_len + i
            page_offset = pos % self.pool.tokens_per_page

            # Allocate new physical page if entering new page boundary
            if page_offset == 0 or not self.block_table.page_ids:
                page_id = self.pool.allocate_page()
                self.block_table.append_block(page_id)
            else:
                page_id = self.block_table.page_ids[-1]
                # Check Copy-On-Write if shared reference count > 1
                if self.pool.ref_counts[page_id] > 1:
                    new_page_id = self.pool.allocate_page()
                    # Copy past page contents
                    old_k, old_v = self.pool.get_page(page_id)
                    new_k, new_v = self.pool.get_page(new_page_id)
                    new_k[:] = old_k[:]
                    new_v[:] = old_v[:]
                    self.pool.free_page(page_id)
                    self.block_table.page_ids[-1] = new_page_id
                    page_id = new_page_id

            k_page, v_page = self.pool.get_page(page_id)
            k_page[layer_idx, :, page_offset, :] = k_arr[0, :, i, :]
            v_page[layer_idx, :, page_offset, :] = v_arr[0, :, i, :]

        self.seq_len += N_new

        return self.retrieve(layer_idx)

    def retrieve(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Reconstructs full sequence (K, V) tensors from non-contiguous pages for layer_idx.
        """
        if self.seq_len == 0:
            empty = np.zeros((1, self.pool.num_kv_heads, 0, self.pool.head_dim), dtype=np.float64)
            return empty, empty

        K_full = np.zeros((1, self.pool.num_kv_heads, self.seq_len, self.pool.head_dim), dtype=np.float64)
        V_full = np.zeros((1, self.pool.num_kv_heads, self.seq_len, self.pool.head_dim), dtype=np.float64)

        for pos in range(self.seq_len):
            phys_page, offset = self.block_table.logical_to_physical(pos, self.pool.tokens_per_page)
            k_page, v_page = self.pool.get_page(phys_page)
            K_full[0, :, pos, :] = k_page[layer_idx, :, offset, :]
            V_full[0, :, pos, :] = v_page[layer_idx, :, offset, :]

        return K_full, V_full

    def fork(self, sequence_id: int = 0, new_sequence_id: int | None = None) -> "PagedKVCache":
        """
        Forks sequence by sharing physical prefix pages (Copy-On-Write).
        """
        sid = new_sequence_id if new_sequence_id is not None else sequence_id
        forked = PagedKVCache(page_pool=self.pool, sequence_id=sid)
        forked.block_table = self.block_table.copy(new_sequence_id=sid)
        forked.seq_len = self.seq_len

        for page_id in forked.block_table.page_ids:
            self.pool.retain_page(page_id)

        return forked

    def release(self) -> None:
        """Releases physical pages allocated to this sequence."""
        for page_id in self.block_table.page_ids:
            self.pool.free_page(page_id)
        self.block_table.page_ids.clear()
        self.seq_len = 0
