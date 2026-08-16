"""
17H — Logical to Physical Block Table for Paged KV Cache.
"""

from typing import List, Tuple


class BlockTable:
    """
    Sequence Block Table mapping logical token blocks to physical page indices.
    """

    def __init__(self, sequence_id: int = 0) -> None:
        self.sequence_id = sequence_id
        self.page_ids: list[int] = []

    def append_block(self, physical_page_id: int) -> None:
        """Appends physical page ID to logical sequence table."""
        self.page_ids.append(physical_page_id)

    def release_block(self) -> int:
        """Pops and returns last physical page ID from logical table."""
        if not self.page_ids:
            raise IndexError("Cannot release block from empty BlockTable.")
        return self.page_ids.pop()

    def get_physical_page(self, logical_block_idx: int) -> int:
        """Returns physical page ID for logical block index."""
        if not (0 <= logical_block_idx < len(self.page_ids)):
            raise IndexError(f"logical_block_idx {logical_block_idx} out of range [0, {len(self.page_ids)})")
        return self.page_ids[logical_block_idx]

    def logical_to_physical(self, token_pos: int, tokens_per_page: int) -> tuple[int, int]:
        """
        Maps absolute token position to (physical_page_id, offset_within_page).
        """
        if token_pos < 0:
            raise ValueError(f"token_pos must be non-negative, got {token_pos}")

        logical_block_idx = token_pos // tokens_per_page
        offset = token_pos % tokens_per_page

        if logical_block_idx >= len(self.page_ids):
            raise IndexError(
                f"token_pos {token_pos} requires logical block {logical_block_idx}, but BlockTable only has {len(self.page_ids)} pages."
            )

        phys_page = self.page_ids[logical_block_idx]
        return phys_page, offset

    def copy(self, new_sequence_id: int = 0) -> "BlockTable":
        """Creates a shallow copy of BlockTable for sequence forking."""
        new_table = BlockTable(sequence_id=new_sequence_id)
        new_table.page_ids = self.page_ids.copy()
        return new_table
