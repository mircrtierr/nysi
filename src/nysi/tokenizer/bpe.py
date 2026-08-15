"""
Lossless Byte-Level Byte Pair Encoding (BPE) Tokenizer implementation.
Guarantees 100% lossless decode(encode(text)) == text for any UTF-8 string.
"""

import json
from pathlib import Path
from typing import Any

from nysi.tokenizer.special_tokens import DEFAULT_SPECIAL_TOKENS, SpecialToken
from nysi.tokenizer.text import (
    count_byte_pair_frequencies,
    get_byte_word_frequencies,
    merge_pair_in_byte_word,
    merge_pair_in_byte_word_freqs,
    pre_tokenize_to_bytes,
)
from nysi.tokenizer.vocabulary import Vocabulary


class BPETokenizer:
    """
    Byte-Level Byte Pair Encoding (BPE) Tokenizer.
    Initializes base vocabulary with 256 raw bytes + special tokens,
    then learns byte pair merges iteratively.
    """

    def __init__(
        self,
        vocab_size: int = 300,
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens if special_tokens is not None else list(DEFAULT_SPECIAL_TOKENS)
        self.vocab = Vocabulary(special_tokens=self.special_tokens)
        self.merges: list[tuple[bytes, bytes]] = []
        self.is_trained: bool = False

    def train(
        self,
        texts: list[str] | str,
        vocab_size: int | None = None,
        num_merges: int | None = None,
    ) -> list[tuple[tuple[bytes, bytes], int]]:
        """
        Trains the Byte-Level BPE tokenizer on a text corpus.

        Args:
            texts: Single string or list of text strings for training.
            vocab_size: Optional override for target vocabulary size.
            num_merges: Optional fixed number of merge iterations.

        Returns:
            List of tuples `((byte_pair_1, byte_pair_2), frequency)` documenting each merge step.
        """
        if isinstance(texts, str):
            texts = [texts]

        target_vocab_size = vocab_size if vocab_size is not None else self.vocab_size
        word_freqs = get_byte_word_frequencies(texts)

        if num_merges is not None:
            max_merges = num_merges
        else:
            max_merges = max(0, target_vocab_size - len(self.vocab))

        merge_history: list[tuple[tuple[bytes, bytes], int]] = []

        for _ in range(max_merges):
            if len(self.vocab) >= target_vocab_size and num_merges is None:
                break

            pair_counts = count_byte_pair_frequencies(word_freqs)
            if not pair_counts:
                break

            # Find most frequent pair. Break ties deterministically.
            best_pair = max(
                pair_counts.keys(),
                key=lambda p: (pair_counts[p], -p[0][0] if p[0] else 0, -p[1][0] if p[1] else 0),
            )
            best_count = pair_counts[best_pair]

            if best_count < 1:
                break

            # Perform merge
            new_bytes = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            self.vocab.add_token(new_bytes)
            word_freqs = merge_pair_in_byte_word_freqs(word_freqs, best_pair)
            merge_history.append((best_pair, best_count))

        self.is_trained = True
        return merge_history

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """
        Encodes a string into a sequence of integer token IDs.
        Guaranteed lossless for all valid UTF-8 strings.
        """
        if not self.is_trained:
            raise RuntimeError("Tokenizer is not trained yet. Call train() or load() first.")

        if not text:
            token_ids: list[int] = []
            if add_special_tokens:
                bos_id = self.vocab.get_id(SpecialToken.BOS)
                eos_id = self.vocab.get_id(SpecialToken.EOS)
                token_ids = [bos_id, eos_id]
            return token_ids

        # Step 1: Pre-tokenize into byte tuples
        word_tuples = pre_tokenize_to_bytes(text)
        token_ids = []

        if add_special_tokens:
            token_ids.append(self.vocab.get_id(SpecialToken.BOS))

        # Step 2: Apply learned byte merges sequentially
        for symbols in word_tuples:
            for pair in self.merges:
                symbols = merge_pair_in_byte_word(symbols, pair)

            for sym in symbols:
                # Guaranteed lookup since all 256 base bytes are present in vocab
                token_id = self.vocab.get_id(sym)
                token_ids.append(token_id)

        if add_special_tokens:
            token_ids.append(self.vocab.get_id(SpecialToken.EOS))

        return token_ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """
        Decodes a sequence of integer token IDs back into text.
        """
        if not self.is_trained:
            raise RuntimeError("Tokenizer is not trained yet. Call train() or load() first.")

        byte_pieces: list[bytes] = []
        special_token_set = set(self.special_tokens)

        for tid in token_ids:
            try:
                token = self.vocab.get_token(tid)
            except KeyError as err:
                raise ValueError(f"Invalid token ID during decoding: {tid}") from err

            if isinstance(token, str):
                if skip_special_tokens and token in special_token_set:
                    continue
                byte_pieces.append(token.encode("utf-8"))
            elif isinstance(token, bytes):
                byte_pieces.append(token)
            else:
                raise TypeError(f"Unexpected token type: {type(token)}")

        combined_bytes = b"".join(byte_pieces)
        return combined_bytes.decode("utf-8", errors="replace")

    def save(self, filepath: str | Path) -> None:
        """Saves tokenizer configuration, vocabulary, and byte merges to a JSON file."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained tokenizer.")

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        serialized_merges = [
            [p[0].decode("latin-1"), p[1].decode("latin-1")] for p in self.merges
        ]

        data = {
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "vocab": self.vocab.to_dict(),
            "merges": serialized_merges,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str | Path) -> "BPETokenizer":
        """Loads a trained tokenizer from a JSON file."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as err:
            raise ValueError(f"Failed to parse tokenizer file: {err}") from err

        required_keys = {"vocab_size", "special_tokens", "vocab", "merges"}
        if not required_keys.issubset(data.keys()):
            raise ValueError(f"Invalid tokenizer data format. Missing required keys: {required_keys - data.keys()}")

        tokenizer = cls(
            vocab_size=data["vocab_size"],
            special_tokens=data["special_tokens"],
        )
        tokenizer.vocab = Vocabulary.from_dict(data["vocab"])
        tokenizer.merges = [
            (m[0].encode("latin-1"), m[1].encode("latin-1")) for m in data["merges"]
        ]
        tokenizer.is_trained = True
        return tokenizer
