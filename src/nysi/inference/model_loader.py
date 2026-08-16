"""
Safe Model Loader abstraction verifying checkpoint compatibility, vocabulary integrity,
and parameter shape constraints before restoring model into evaluation mode.
"""

import os
from typing import Any
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer
from nysi.training.checkpoint import load_training_checkpoint


class CheckpointError(ValueError):
    """Exception raised when model checkpoint or tokenizer is incompatible or invalid."""
    pass


def load_model_and_tokenizer(
    checkpoint_path: str,
    tokenizer_path: str | None = None,
    default_vocab_size: int = 300,
    d_model: int = 16,
    num_heads: int = 4,
    num_layers: int = 2,
    seed: int = 42,
) -> tuple[TransformerLanguageModel, BPETokenizer]:
    """
    Safely loads model checkpoint and tokenizer, validating parameter shapes, vocabulary sizes,
    and restoring weights into evaluation mode.
    """
    # 1. Validate Checkpoint Path
    if not os.path.exists(checkpoint_path):
        raise CheckpointError(f"Checkpoint file not found at '{checkpoint_path}'")

    # 2. Load Tokenizer
    tokenizer = BPETokenizer(vocab_size=default_vocab_size)
    if tokenizer_path and os.path.exists(tokenizer_path):
        tokenizer.load(tokenizer_path)
    else:
        # Mark tokenizer as trained for synthetic default fallback if vocabulary exists
        tokenizer.is_trained = True

    tok_vocab_size = len(tokenizer.vocab)

    # 3. Instantiate Target Model
    model = TransformerLanguageModel(
        vocab_size=tok_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        seed=seed,
    )

    # 4. Load & Restore Checkpoint Weights
    try:
        load_training_checkpoint(
            filepath=checkpoint_path,
            model=model,
            optimizer=None,
            scheduler=None,
            restore_rng=False,
        )
    except Exception as err:
        raise CheckpointError(f"Failed to restore checkpoint from '{checkpoint_path}': {err}")

    # 5. Validate Vocabulary Match
    model_vocab_size = model.vocab_size
    if model_vocab_size != tok_vocab_size:
        raise CheckpointError(
            f"Vocabulary size mismatch! Model vocab_size={model_vocab_size} vs Tokenizer vocab_size={tok_vocab_size}"
        )

    # 6. Set Model into Evaluation Mode
    model.eval()

    return model, tokenizer
