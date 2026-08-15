"""
Byte-level text pre-tokenization and symbol sequence utilities for BPE algorithm.
"""

from collections import Counter
import re


def pre_tokenize_to_bytes(text: str) -> list[tuple[bytes, ...]]:
    """
    Pre-tokenizes text into byte tuples representing words, whitespace, and punctuation.
    Preserves exact whitespace, symbols, punctuation, and multi-byte UTF-8 sequences.
    """
    if not text:
        return []

    # Regex splits words, non-whitespace punctuation/symbols, and whitespace
    tokens = re.findall(r"\w+|[^\w\s]|\s+", text)
    byte_tuples: list[tuple[bytes, ...]] = []

    for token in tokens:
        token_bytes = token.encode("utf-8")
        # Split token_bytes into individual 1-byte units
        single_bytes = tuple(bytes([b]) for b in token_bytes)
        byte_tuples.append(single_bytes)

    return byte_tuples


def get_byte_word_frequencies(texts: list[str] | str) -> dict[tuple[bytes, ...], int]:
    """
    Converts training text(s) into a frequency map of single-byte tuples.
    """
    if isinstance(texts, str):
        texts = [texts]

    counts: Counter[tuple[bytes, ...]] = Counter()
    for text in texts:
        tuples = pre_tokenize_to_bytes(text)
        for t in tuples:
            counts[t] += 1
    return dict(counts)


def count_byte_pair_frequencies(
    word_freqs: dict[tuple[bytes, ...], int]
) -> dict[tuple[bytes, bytes], int]:
    """
    Counts total occurrences of adjacent byte pairs across word tuples,
    weighted by each word's frequency.
    """
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    for word_tuple, freq in word_freqs.items():
        for i in range(len(word_tuple) - 1):
            pair = (word_tuple[i], word_tuple[i + 1])
            pair_counts[pair] += freq
    return dict(pair_counts)


def merge_pair_in_byte_word(
    word_tuple: tuple[bytes, ...], pair: tuple[bytes, bytes]
) -> tuple[bytes, ...]:
    """
    Replaces adjacent occurrences of `pair` in `word_tuple` with the merged byte sequence.
    Example: (b'l', b'o') with pair (b'l', b'o') -> (b'lo',)
    """
    new_symbols: list[bytes] = []
    i = 0
    p1, p2 = pair
    merged_bytes = p1 + p2

    while i < len(word_tuple):
        if i < len(word_tuple) - 1 and word_tuple[i] == p1 and word_tuple[i + 1] == p2:
            new_symbols.append(merged_bytes)
            i += 2
        else:
            new_symbols.append(word_tuple[i])
            i += 1
    return tuple(new_symbols)


def merge_pair_in_byte_word_freqs(
    word_freqs: dict[tuple[bytes, ...], int], pair: tuple[bytes, bytes]
) -> dict[tuple[bytes, ...], int]:
    """Applies `merge_pair_in_byte_word` to all word byte tuples in the frequency map."""
    new_freqs: dict[tuple[bytes, ...], int] = {}
    for word_tuple, freq in word_freqs.items():
        new_word = merge_pair_in_byte_word(word_tuple, pair)
        new_freqs[new_word] = new_freqs.get(new_word, 0) + freq
    return new_freqs
