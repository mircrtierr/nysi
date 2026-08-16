"""
Manual TF-IDF Lexical Code Indexing and Persistence using Python and NumPy.
"""

import json
import os
import re
import numpy as np
from nysi.codebase.chunker import CodeChunk


def tokenize_code_identifier(text: str) -> list[str]:
    """
    Tokenizes programming identifiers, paths, camelCase, snake_case, PascalCase, and kebab-case.

    Example:
        'getUserProfile_by_id' -> ['get', 'user', 'profile', 'by', 'id', 'getuserprofile_by_id']
    """
    if not text:
        return []

    # Extract words, numbers, and identifiers
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", text)
    tokens: set[str] = set()

    for token in raw_tokens:
        lower_token = token.lower()
        tokens.add(lower_token)

        # Split camelCase / PascalCase
        camel_sub = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|[0-9]+", token)
        for sub in camel_sub:
            if len(sub) >= 2:
                tokens.add(sub.lower())

        # Split snake_case / kebab-case
        snake_subs = re.split(r"[_\-]+", token)
        for sub in snake_subs:
            if len(sub) >= 2:
                tokens.add(sub.lower())

    return sorted(list(tokens))


class CodeIndex:
    """
    TF-IDF Code Index implementing lexical search over code chunks with NumPy matrix operations.
    """

    def __init__(self) -> None:
        self.chunks: list[CodeChunk] = []
        self.chunk_map: dict[str, CodeChunk] = {}
        self.vocabulary: dict[str, int] = {}
        self.idf_vector: np.ndarray | None = None
        self.tfidf_matrix: np.ndarray | None = None

    def add(self, chunk: CodeChunk) -> None:
        """Adds a CodeChunk to the index."""
        if chunk.chunk_id in self.chunk_map:
            self.remove(chunk.chunk_id)
        self.chunks.append(chunk)
        self.chunk_map[chunk.chunk_id] = chunk

    def remove(self, chunk_id: str) -> None:
        """Removes a CodeChunk by chunk_id from the index."""
        if chunk_id in self.chunk_map:
            del self.chunk_map[chunk_id]
            self.chunks = [c for c in self.chunks if c.chunk_id != chunk_id]

    def clear(self) -> None:
        """Clears all entries from index."""
        self.chunks.clear()
        self.chunk_map.clear()
        self.vocabulary.clear()
        self.idf_vector = None
        self.tfidf_matrix = None

    def build_index(self) -> None:
        """
        Computes TF-IDF matrix across all indexed code chunks.
        """
        if not self.chunks:
            self.vocabulary.clear()
            self.idf_vector = None
            self.tfidf_matrix = None
            return

        # Step 1: Collect document tokens for each chunk
        chunk_tokens_list: list[list[str]] = []
        vocab_set: set[str] = set()

        for chunk in self.chunks:
            # Aggregate text from source code, file path, symbol name, signature, and docstring
            meta_str = f"{chunk.file_path} {chunk.symbol_name or ''} {chunk.metadata.get('signature', '')} {chunk.metadata.get('docstring', '')}"
            full_text = f"{meta_str}\n{chunk.source_code}"
            tokens = tokenize_code_identifier(full_text)
            chunk_tokens_list.append(tokens)
            vocab_set.update(tokens)

        sorted_vocab = sorted(list(vocab_set))
        self.vocabulary = {term: idx for idx, term in enumerate(sorted_vocab)}
        V = len(sorted_vocab)
        N = len(self.chunks)

        if V == 0:
            self.idf_vector = None
            self.tfidf_matrix = None
            return

        # Step 2: Compute Document Frequencies (DF)
        df = np.zeros(V, dtype=np.float64)
        tf_matrix = np.zeros((N, V), dtype=np.float64)

        for i, tokens in enumerate(chunk_tokens_list):
            if not tokens:
                continue
            unique_terms = set(tokens)
            for term in unique_terms:
                j = self.vocabulary[term]
                df[j] += 1.0

            # Term frequencies (TF)
            total_terms = len(tokens)
            for term in tokens:
                j = self.vocabulary[term]
                tf_matrix[i, j] += 1.0 / total_terms

        # Step 3: Compute Inverse Document Frequency (IDF)
        self.idf_vector = np.log((N + 1.0) / (df + 1.0)) + 1.0  # (V,)

        # Step 4: Compute TF-IDF matrix and L2 normalize rows
        tfidf = tf_matrix * self.idf_vector  # (N, V)
        row_norms = np.sqrt(np.sum(tfidf ** 2, axis=-1, keepdims=True))
        row_norms[row_norms == 0] = 1.0

        self.tfidf_matrix = tfidf / row_norms  # (N, V)

    def query_vector(self, query_text: str) -> np.ndarray | None:
        """Converts query text into normalized TF-IDF vector."""
        if not self.vocabulary or self.idf_vector is None:
            return None

        tokens = tokenize_code_identifier(query_text)
        if not tokens:
            return None

        V = len(self.vocabulary)
        q_tf = np.zeros(V, dtype=np.float64)
        total_terms = len(tokens)

        for term in tokens:
            if term in self.vocabulary:
                j = self.vocabulary[term]
                q_tf[j] += 1.0 / total_terms

        q_tfidf = q_tf * self.idf_vector
        norm = np.sqrt(np.sum(q_tfidf ** 2))
        if norm > 0:
            q_tfidf /= norm

        return q_tfidf

    def save(self, directory_path: str) -> None:
        """Serializes index metadata and TF-IDF vectors to disk (.nysi/ directory)."""
        os.makedirs(directory_path, exist_ok=True)
        self.build_index()

        metadata_path = os.path.join(directory_path, "index.json")
        vectors_path = os.path.join(directory_path, "vectors.npz")

        chunk_data = [
            {
                "chunk_id": c.chunk_id,
                "file_path": c.file_path,
                "language": c.language,
                "symbol_name": c.symbol_name,
                "symbol_type": c.symbol_type,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "parent_symbol": c.parent_symbol,
                "source_code": c.source_code,
                "metadata": c.metadata,
            }
            for c in self.chunks
        ]

        index_json = {
            "vocabulary": self.vocabulary,
            "chunks": chunk_data,
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(index_json, f, indent=2)

        if self.tfidf_matrix is not None and self.idf_vector is not None:
            np.savez_compressed(
                vectors_path,
                tfidf_matrix=self.tfidf_matrix,
                idf_vector=self.idf_vector,
            )

    def load(self, directory_path: str) -> None:
        """Loads serialized index metadata and TF-IDF vectors from disk."""
        metadata_path = os.path.join(directory_path, "index.json")
        vectors_path = os.path.join(directory_path, "vectors.npz")

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Index file not found: {metadata_path}")

        with open(metadata_path, "r", encoding="utf-8") as f:
            index_json = json.load(f)

        self.vocabulary = index_json["vocabulary"]
        self.chunks.clear()
        self.chunk_map.clear()

        for d in index_json["chunks"]:
            chunk = CodeChunk(
                chunk_id=d["chunk_id"],
                file_path=d["file_path"],
                language=d["language"],
                symbol_name=d["symbol_name"],
                symbol_type=d["symbol_type"],
                start_line=d["start_line"],
                end_line=d["end_line"],
                parent_symbol=d["parent_symbol"],
                source_code=d["source_code"],
                metadata=d.get("metadata", {}),
            )
            self.chunks.append(chunk)
            self.chunk_map[chunk.chunk_id] = chunk

        if os.path.exists(vectors_path):
            data = np.load(vectors_path)
            self.tfidf_matrix = data["tfidf_matrix"]
            self.idf_vector = data["idf_vector"]
        else:
            self.build_index()
