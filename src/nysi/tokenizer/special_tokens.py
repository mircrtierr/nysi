"""
Special tokens definition and deterministic ID assignments for NYSI.
"""

from typing import Final


class SpecialToken:
    """Constants for standard special tokens."""
    PAD: Final[str] = "<PAD>"
    UNK: Final[str] = "<UNK>"
    BOS: Final[str] = "<BOS>"
    EOS: Final[str] = "<EOS>"


# Fixed deterministic ordering of special tokens starting at ID 0
DEFAULT_SPECIAL_TOKENS: Final[list[str]] = [
    SpecialToken.PAD,  # ID 0
    SpecialToken.UNK,  # ID 1
    SpecialToken.BOS,  # ID 2
    SpecialToken.EOS,  # ID 3
]
