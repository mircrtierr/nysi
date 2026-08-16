"""
21A — Real Dataset Processing Pipeline (DatasetPipeline).
Pipeline: Raw Text -> Cleaning -> Deduplication -> Quality Filtering -> Tokenizer -> Train / Val / Test.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Any, Tuple
import numpy as np


@dataclass
class DatasetPipelineStats:
    raw_documents_count: int
    cleaned_documents_count: int
    deduplicated_documents_count: int
    filtered_documents_count: int
    total_tokens_count: int
    train_tokens_count: int
    val_tokens_count: int
    test_tokens_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DatasetPipeline:
    """
    End-to-end dataset processing pipeline from raw text ingestion to deterministic train/val/test token splits.
    """

    @classmethod
    def clean_text(cls, text: str) -> str:
        """Cleans raw text by normalizing whitespace and stripping non-printable ASCII/Unicode control characters."""
        if not text:
            return ""
        # Remove non-printable control characters except newline and tab
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        # Normalize excessive space while keeping paragraph breaks
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        return cleaned.strip()

    @classmethod
    def deduplicate_documents(cls, docs: list[str]) -> list[str]:
        """Deduplicates documents using SHA-256 content hashes."""
        unique_docs: list[str] = []
        seen_hashes: set[str] = set()

        for doc in docs:
            c = cls.clean_text(doc)
            if not c:
                continue
            h = hashlib.sha256(c.encode("utf-8")).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                unique_docs.append(c)

        return unique_docs

    @classmethod
    def filter_documents(
        cls,
        docs: list[str],
        min_char_len: int = 10,
        max_char_len: int = 50000,
    ) -> list[str]:
        """Filters documents based on length and basic quality rules."""
        valid_docs: list[str] = []
        for doc in docs:
            if min_char_len <= len(doc) <= max_char_len:
                valid_docs.append(doc)
        return valid_docs

    @classmethod
    def process_and_split(
        cls,
        raw_documents: list[str],
        tokenizer: Any = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, DatasetPipelineStats]:
        """
        Executes end-to-end dataset pipeline and returns train, val, and test token ID arrays along with pipeline statistics.
        """
        np.random.seed(seed)
        cleaned = [cls.clean_text(d) for d in raw_documents]
        deduped = cls.deduplicate_documents(cleaned)
        filtered = cls.filter_documents(deduped)

        all_tokens: list[int] = []
        for doc in filtered:
            if tokenizer is not None and hasattr(tokenizer, "encode"):
                toks = tokenizer.encode(doc)
            else:
                # Fallback byte-level tokenization if tokenizer is not provided
                toks = [ord(c) % 256 for c in doc]
            all_tokens.extend(toks)

        tokens_arr = np.array(all_tokens, dtype=np.int64)
        N = len(tokens_arr)

        n_train = int(N * train_ratio)
        n_val = int(N * val_ratio)

        train_tokens = tokens_arr[:n_train]
        val_tokens = tokens_arr[n_train : n_train + n_val]
        test_tokens = tokens_arr[n_train + n_val :]

        stats = DatasetPipelineStats(
            raw_documents_count=len(raw_documents),
            cleaned_documents_count=len(cleaned),
            deduplicated_documents_count=len(deduped),
            filtered_documents_count=len(filtered),
            total_tokens_count=N,
            train_tokens_count=len(train_tokens),
            val_tokens_count=len(val_tokens),
            test_tokens_count=len(test_tokens),
        )

        return train_tokens, val_tokens, test_tokens, stats
