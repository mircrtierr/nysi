"""
Special conversational tokens definition and safe vocabulary/embedding extension helpers.
"""

from typing import Any
import numpy as np
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.tensor import Tensor
from nysi.tokenizer.special_tokens import SpecialToken


class AlignmentSpecialToken:
    """Constants for alignment and conversational special tokens."""

    PAD: str = SpecialToken.PAD
    UNK: str = SpecialToken.UNK
    BOS: str = SpecialToken.BOS
    EOS: str = SpecialToken.EOS
    SYSTEM: str = "<SYSTEM>"
    USER: str = "<USER>"
    ASSISTANT: str = "<ASSISTANT>"


def extend_model_vocabulary(
    model: TransformerLanguageModel,
    new_vocab_size: int,
    seed: int = 42,
) -> None:
    """
    Safely resizes model embedding and language model projection head matrices
    to support an expanded vocabulary size without altering existing parameters.
    """
    old_vocab_size = model.vocab_size
    if new_vocab_size <= old_vocab_size:
        return  # No expansion needed

    d_model = model.d_model
    rng = np.random.default_rng(seed)

    # 1. Extend Embedding Matrix
    old_embed_data = model.embedding.weight.data
    new_embed_rows = rng.normal(loc=0.0, scale=0.02, size=(new_vocab_size - old_vocab_size, d_model))
    new_embed_data = np.vstack([old_embed_data, new_embed_rows])

    model.embedding.weight = Tensor(new_embed_data, requires_grad=True)
    model.embedding.num_embeddings = new_vocab_size
    model.vocab_size = new_vocab_size

    # 2. Update Output Projection / Tied Head
    if model.tie_embeddings:
        model.lm_head.proj.weights = model.embedding.weight.transpose()
    else:
        old_head_data = model.lm_head.proj.weights.data
        new_head_cols = rng.normal(loc=0.0, scale=0.02, size=(d_model, new_vocab_size - old_vocab_size))
        new_head_data = np.hstack([old_head_data, new_head_cols])
        model.lm_head.proj.weights = Tensor(new_head_data, requires_grad=True)

    if hasattr(model.lm_head, "vocab_size"):
        model.lm_head.vocab_size = new_vocab_size
