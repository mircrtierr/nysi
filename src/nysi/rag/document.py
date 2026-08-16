"""
Document Data Model representing ingested text files and metadata.
"""

from dataclasses import dataclass, field
import hashlib
import time
from typing import Any


@dataclass
class Document:
    """Represents a text document ingested into the RAG system."""

    content: str
    doc_id: str | None = None
    source: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise ValueError("Document content must be a string")
        if self.doc_id is None:
            self.doc_id = hashlib.sha256(self.content.encode("utf-8")).hexdigest()[:16]
