"""
Vocabulary management for mapping string/byte tokens to integer IDs and vice versa.
Supports Byte-Level BPE base vocabulary initialization (256 raw bytes + special tokens).
"""

from typing import Any, Union
from nysi.tokenizer.special_tokens import DEFAULT_SPECIAL_TOKENS, SpecialToken

TokenTypes = Union[str, bytes]


class Vocabulary:
    """
    Manages bidirectional mappings between string/byte tokens and unique integer IDs.
    Base vocabulary contains special tokens (IDs 0..3) followed by all 256 byte values (IDs 4..259).
    """

    def __init__(self, special_tokens: list[str] | None = None) -> None:
        self.token_to_id: dict[TokenTypes, int] = {}
        self.id_to_token: dict[int, TokenTypes] = {}

        # Step 1: Register special tokens first (IDs 0..3)
        tokens_to_add = special_tokens if special_tokens is not None else DEFAULT_SPECIAL_TOKENS
        for token in tokens_to_add:
            self.add_token(token)

        # Step 2: Register all 256 single-byte values (IDs 4..259)
        for b in range(256):
            self.add_token(bytes([b]))

    def add_token(self, token: TokenTypes) -> int:
        """Adds a string or byte token to the vocabulary if not present and returns its ID."""
        if token not in self.token_to_id:
            new_id = len(self.token_to_id)
            self.token_to_id[token] = new_id
            self.id_to_token[new_id] = token
            return new_id
        return self.token_to_id[token]

    def get_id(self, token: TokenTypes) -> int:
        """Returns integer ID for token. Returns <UNK> ID if token is missing."""
        if token in self.token_to_id:
            return self.token_to_id[token]
        if SpecialToken.UNK in self.token_to_id:
            return self.token_to_id[SpecialToken.UNK]
        raise KeyError(f"Token {token!r} not found in vocabulary.")

    def get_token(self, token_id: int) -> TokenTypes:
        """Returns string/byte token for integer ID. Raises KeyError if ID is invalid."""
        if token_id in self.id_to_token:
            return self.id_to_token[token_id]
        raise KeyError(f"Token ID {token_id} not found in vocabulary.")

    def __contains__(self, token: TokenTypes) -> bool:
        return token in self.token_to_id

    def __len__(self) -> int:
        return len(self.token_to_id)

    def to_dict(self) -> dict[str, Any]:
        """Serializes vocabulary state to a JSON-compatible dictionary using latin-1 encoding."""
        serialized_map: dict[str, int] = {}
        for token, tid in self.token_to_id.items():
            if isinstance(token, str):
                key = f"str:{token}"
            elif isinstance(token, bytes):
                key = f"bytes:{token.decode('latin-1')}"
            else:
                raise TypeError(f"Unsupported token type: {type(token)}")
            serialized_map[key] = tid

        return {"serialized_map": serialized_map}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Vocabulary":
        """Deserializes vocabulary state from a dictionary."""
        if "serialized_map" not in data:
            raise ValueError("Invalid vocabulary data: missing 'serialized_map' key.")

        vocab = cls(special_tokens=[])
        vocab.token_to_id.clear()
        vocab.id_to_token.clear()

        for key, tid in data["serialized_map"].items():
            if key.startswith("str:"):
                token: TokenTypes = key[4:]
            elif key.startswith("bytes:"):
                token = key[6:].encode("latin-1")
            else:
                raise ValueError(f"Invalid serialized token key prefix: {key}")

            vocab.token_to_id[token] = tid
            vocab.id_to_token[tid] = token

        return vocab
