"""
RAG Context formatting and headroom budgeting integration.
"""

from dataclasses import dataclass
from typing import Any
from nysi.rag.retriever import RetrievalResult


@dataclass
class RAGContext:
    """Formatted RAG context payload for LLM injection."""

    results: list[RetrievalResult]
    formatted_text: str
    token_count: int
    sources: list[str]


def format_rag_context(
    results: list[RetrievalResult],
    max_tokens: int | None = None,
    tokenizer: Any | None = None,
) -> RAGContext:
    """
    Formats retrieved chunks into structured context text while respecting token budgets.
    """
    if not results:
        return RAGContext(results=[], formatted_text="", token_count=0, sources=[])

    chunks_text: list[str] = []
    sources: list[str] = []
    total_tokens = 0

    for idx, r in enumerate(results, 1):
        src = r.chunk.metadata.get("source", "doc")
        header = f"--- Document [{idx}] ({src}) ---"
        body = r.chunk.content
        section = f"{header}\n{body}\n"

        if tokenizer is not None and max_tokens is not None:
            sec_tokens = len(tokenizer.encode(section, add_special_tokens=False))
            if total_tokens + sec_tokens > max_tokens:
                break
            total_tokens += sec_tokens
        elif max_tokens is not None:
            sec_tokens = len(section.split())
            if total_tokens + sec_tokens > max_tokens:
                break
            total_tokens += sec_tokens

        chunks_text.append(section)
        sources.append(src)

    formatted = "\n".join(chunks_text)
    if tokenizer is not None and total_tokens == 0:
        total_tokens = len(tokenizer.encode(formatted, add_special_tokens=False))

    return RAGContext(
        results=results[: len(chunks_text)],
        formatted_text=formatted,
        token_count=total_tokens,
        sources=list(set(sources)),
    )
