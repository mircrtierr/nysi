"""
Context Window Builder converting retrieved code chunks into structured prompt windows for NYSI.
"""

from typing import Sequence
from nysi.codebase.retriever import RankedCodeContext


class ContextBuilder:
    """
    Context Window Builder transforming ranked code retrieval results into a formatted,
    duplicate-free prompt context window bounded by max_context_characters.
    """

    def __init__(self, max_context_characters: int = 4000) -> None:
        if max_context_characters <= 0:
            raise ValueError(f"max_context_characters must be positive, got {max_context_characters}")
        self.max_context_characters = max_context_characters

    def build(
        self,
        query: str,
        retrieved_contexts: Sequence[RankedCodeContext],
    ) -> str:
        """
        Builds structured prompt string containing relevant repository snippets.
        """
        system_header = "SYSTEM CONTEXT:\nYou are analyzing an existing software repository.\n\nRELEVANT REPOSITORY CODE SNIPPETS:\n"
        user_footer = f"\nUSER QUESTION:\n{query}\n"

        available_chars = self.max_context_characters - len(system_header) - len(user_footer)
        if available_chars <= 0:
            available_chars = 100

        seen_chunk_ids = set()
        snippet_blocks: list[str] = []
        curr_chars = 0

        for res in retrieved_contexts:
            chunk = res.chunk
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)

            sym_str = f" ({chunk.symbol_type} {chunk.symbol_name})" if chunk.symbol_name else ""
            block_header = f"--- {chunk.file_path}:{chunk.start_line}-{chunk.end_line}{sym_str} ---"
            block_content = f"{block_header}\n{chunk.source_code}\n\n"

            if curr_chars + len(block_content) > available_chars:
                # Truncate block content if space is limited
                remaining = available_chars - curr_chars
                if remaining > len(block_header) + 20:
                    truncated_code = chunk.source_code[: remaining - len(block_header) - 30]
                    snippet_blocks.append(f"{block_header}\n{truncated_code}\n[... truncated]\n\n")
                break

            snippet_blocks.append(block_content)
            curr_chars += len(block_content)

        full_prompt = f"{system_header}{''.join(snippet_blocks)}{user_footer}"
        return full_prompt
