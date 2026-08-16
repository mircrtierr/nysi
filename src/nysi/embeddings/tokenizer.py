"""
Lightweight text tokenizer for dense semantic embedding models.
"""

import re
from typing import Sequence
import numpy as np


class EmbeddingTokenizer:
    """
    Subword / Word Tokenizer mapping string inputs to integer token ID arrays and attention masks.
    """

    def __init__(self, vocab_size: int = 512, max_len: int = 128) -> None:
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.vocab: dict[str, int] = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2}
        self.inv_vocab: dict[int, str] = {0: "<PAD>", 1: "<UNK>", 2: "<CLS>"}

    def fit(self, texts: Sequence[str]) -> None:
        """Builds vocabulary from text corpus."""
        words: set[str] = set()
        for t in texts:
            tokens = re.findall(r"\b\w+\b", t.lower())
            words.update(tokens)

        sorted_words = sorted(words)
        for w in sorted_words:
            if len(self.vocab) >= self.vocab_size:
                break
            idx = len(self.vocab)
            self.vocab[w] = idx
            self.inv_vocab[idx] = w

    def encode(self, text: str, add_cls: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """
        Encodes text into (token_ids_array, attention_mask_array) of shape (max_len,).
        """
        words = re.findall(r"\b\w+\b", text.lower())
        tokens: list[int] = []

        if add_cls:
            tokens.append(self.vocab.get("<CLS>", 2))

        for w in words:
            tokens.append(self.vocab.get(w, self.vocab.get("<UNK>", 1)))

        tokens = tokens[: self.max_len]
        seq_len = len(tokens)

        token_ids = np.zeros(self.max_len, dtype=int)
        token_ids[:seq_len] = tokens

        mask = np.zeros(self.max_len, dtype=np.float64)
        mask[:seq_len] = 1.0

        return token_ids, mask
