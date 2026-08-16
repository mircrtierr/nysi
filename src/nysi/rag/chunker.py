"""
Document Chunker splitting raw documents into overlapping text chunks.
"""

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Sequence
from nysi.rag.document import Document


@dataclass
class DocumentChunk:
    """A contiguous chunk of text extracted from a Document."""

    chunk_id: str
    doc_id: str
    content: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)


class Chunker:
    """
    Splits documents into fixed-size overlapping text chunks.
    Supports .txt, .md, .json, and .jsonl data formats.
    """

    def __init__(self, chunk_size: int = 256, chunk_overlap: int = 32) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap must be in [0, chunk_size), got {chunk_overlap}")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: Document) -> list[DocumentChunk]:
        """
        Splits single document into overlapping DocumentChunk objects.
        """
        content = doc.content.strip()
        if not content:
            return []

        chunks: list[DocumentChunk] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0
        N = len(content)

        chunk_idx = 0
        while start < N:
            end = min(start + self.chunk_size, N)
            chunk_text = content[start:end]

            raw_str = f"{doc.doc_id}:{start}:{end}:{chunk_text}"
            chunk_id = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]

            meta = dict(doc.metadata)
            meta["chunk_index"] = chunk_idx
            meta["source"] = doc.source

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id or "doc",
                    content=chunk_text,
                    start_char=start,
                    end_char=end,
                    metadata=meta,
                )
            )

            chunk_idx += 1
            if end >= N:
                break
            start += step

        return chunks

    def chunk_file(self, filepath: str) -> list[DocumentChunk]:
        """Loads and chunks document from disk based on file extension."""
        with open(filepath, "r", encoding="utf-8") as f:
            raw = f.read()

        if filepath.endswith(".jsonl"):
            chunks: list[DocumentChunk] = []
            for line_no, line in enumerate(raw.splitlines()):
                line = line.strip()
                if line:
                    data = json.loads(line)
                    text = data.get("text") or data.get("content") or json.dumps(data)
                    doc = Document(content=text, source=filepath, metadata={"line_no": line_no})
                    chunks.extend(self.chunk_document(doc))
            return chunks
        elif filepath.endswith(".json"):
            data = json.loads(raw)
            text = json.dumps(data, indent=2) if not isinstance(data, str) else data
            doc = Document(content=text, source=filepath)
            return self.chunk_document(doc)
        else:
            doc = Document(content=raw, source=filepath)
            return self.chunk_document(doc)
