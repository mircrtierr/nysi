"""
Document Index constructing TF-IDF term frequency-inverse document frequency matrix.
"""

import re
from typing import Sequence
import numpy as np
from nysi.rag.chunker import DocumentChunk


def tokenize_text(text: str) -> list[str]:
    """Tokenizes raw text into lowercase alphanumeric word terms."""
    return re.findall(r"\b\w+\b", text.lower())


class DocumentIndex:
    """
    TF-IDF Vector Index for Document Chunks using pure NumPy matrix math.
    Zero external vector databases required.
    """

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.vocab: dict[str, int] = {}
        self.idf_vector: np.ndarray | None = None
        self.tfidf_matrix: np.ndarray | None = None

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Adds document chunks and builds TF-IDF index."""
        self.chunks.extend(chunks)
        self.build_index()

    def build_index(self) -> None:
        """Builds vocabulary, IDF vector, and TF-IDF matrix over indexed chunks."""
        if not self.chunks:
            self.vocab = {}
            self.idf_vector = None
            self.tfidf_matrix = None
            return

        tokenized_chunks: list[list[str]] = []
        all_words: set[str] = set()

        for chunk in self.chunks:
            tokens = tokenize_text(chunk.content)
            tokenized_chunks.append(tokens)
            all_words.update(tokens)

        sorted_vocab = sorted(all_words)
        self.vocab = {word: idx for idx, word in enumerate(sorted_vocab)}
        V = len(self.vocab)
        N = len(self.chunks)

        if V == 0:
            self.tfidf_matrix = np.zeros((N, 0), dtype=np.float64)
            self.idf_vector = np.zeros(0, dtype=np.float64)
            return

        # 1. Term Frequency (TF)
        tf_matrix = np.zeros((N, V), dtype=np.float64)
        doc_counts = np.zeros(V, dtype=np.float64)

        for i, tokens in enumerate(tokenized_chunks):
            if not tokens:
                continue
            unique_terms, counts = np.unique(tokens, return_counts=True)
            total = len(tokens)

            for term, count in zip(unique_terms, counts):
                if term in self.vocab:
                    col = self.vocab[term]
                    tf_matrix[i, col] = count / float(total)
                    doc_counts[col] += 1.0

        # 2. Inverse Document Frequency (IDF)
        self.idf_vector = np.log((N + 1.0) / (doc_counts + 1.0)) + 1.0

        # 3. TF-IDF Matrix
        tfidf = tf_matrix * self.idf_vector

        # 4. L2 Normalization
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self.tfidf_matrix = tfidf / norms

    def query_vector(self, query_text: str) -> np.ndarray | None:
        """Computes L2-normalized TF-IDF vector for a query string."""
        if self.tfidf_matrix is None or self.idf_vector is None or not self.vocab:
            return None

        V = len(self.vocab)
        q_vec = np.zeros(V, dtype=np.float64)
        tokens = tokenize_text(query_text)

        if not tokens:
            return q_vec

        unique_terms, counts = np.unique(tokens, return_counts=True)
        total = len(tokens)

        for term, count in zip(unique_terms, counts):
            if term in self.vocab:
                col = self.vocab[term]
                tf = count / float(total)
                q_vec[col] = tf * self.idf_vector[col]

        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm

        return q_vec
