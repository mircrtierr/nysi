"""
Persistent Memory Store data structures and JSON/SQLite local file persistence.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
import time
from typing import Any, Sequence


@dataclass
class MemoryItem:
    """A single persistent memory entry."""

    content: str
    memory_id: str | None = None
    source: str = "user"
    importance: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.memory_id is None:
            raw = f"{self.content}:{self.created_at}"
            self.memory_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Serializes MemoryItem to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        """Deserializes MemoryItem from dictionary."""
        return cls(**data)


class MemoryStore:
    """
    Persistent Local Storage for Long-Term Memory Items using JSON persistence.
    Zero external database server dependencies.
    """

    def __init__(self, filepath: str | None = None) -> None:
        self.filepath = filepath
        self._items: dict[str, MemoryItem] = {}
        if self.filepath and os.path.exists(self.filepath):
            self.load()

    def store(self, item: MemoryItem) -> str:
        """Stores or updates a memory item in persistent storage."""
        item.updated_at = time.time()
        self._items[item.memory_id or "mem"] = item
        if self.filepath:
            self.save()
        return item.memory_id or "mem"

    def get(self, memory_id: str) -> MemoryItem | None:
        """Retrieves memory item by ID."""
        return self._items.get(memory_id)

    def list_all(self) -> list[MemoryItem]:
        """Returns list of all stored MemoryItem instances."""
        return list(self._items.values())

    def delete(self, memory_id: str) -> bool:
        """Deletes a memory item by ID."""
        if memory_id in self._items:
            del self._items[memory_id]
            if self.filepath:
                self.save()
            return True
        return False

    def clear(self) -> None:
        """Clears all stored memory entries."""
        self._items.clear()
        if self.filepath:
            self.save()

    def save(self, filepath: str | None = None) -> None:
        """Saves all stored memories to JSON file."""
        target = filepath or self.filepath
        if not target:
            return
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        data = [item.to_dict() for item in self._items.values()]
        with open(target, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str | None = None) -> None:
        """Loads memories from JSON file."""
        target = filepath or self.filepath
        if not target or not os.path.exists(target):
            return
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._items = {item["memory_id"]: MemoryItem.from_dict(item) for item in data}
