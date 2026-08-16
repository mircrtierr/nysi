"""
Deterministic Dataset Splitting with Prompt-Level Deduplication.
"""

import hashlib
from typing import Sequence
import numpy as np
from nysi.alignment.data import Conversation


def split_instruction_dataset(
    conversations: Sequence[Conversation],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[Conversation], list[Conversation], list[Conversation]]:
    """
    Splits conversations into train, validation, and test subsets.
    Performs prompt-level deduplication to guarantee zero prompt leakage across splits.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Ratios must sum to 1.0, got {train_ratio:.2f} + {val_ratio:.2f} + {test_ratio:.2f} = {train_ratio+val_ratio+test_ratio:.2f}"
        )

    # 1. Group conversations by prompt hash to prevent cross-split leakage
    prompt_groups: dict[str, list[Conversation]] = {}
    for conv in conversations:
        prompt_str = "".join(m.content for m in conv.messages if m.role == "user")
        p_hash = hashlib.sha256(prompt_str.encode("utf-8")).hexdigest()
        if p_hash not in prompt_groups:
            prompt_groups[p_hash] = []
        prompt_groups[p_hash].append(conv)

    unique_hashes = list(prompt_groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_hashes)

    total_groups = len(unique_hashes)
    train_end = int(total_groups * train_ratio)
    val_end = train_end + int(total_groups * val_ratio)

    train_hashes = unique_hashes[:train_end]
    val_hashes = unique_hashes[train_end:val_end]
    test_hashes = unique_hashes[val_end:]

    train_convs: list[Conversation] = []
    for h in train_hashes:
        train_convs.extend(prompt_groups[h])

    val_convs: list[Conversation] = []
    for h in val_hashes:
        val_convs.extend(prompt_groups[h])

    test_convs: list[Conversation] = []
    for h in test_hashes:
        test_convs.extend(prompt_groups[h])

    return train_convs, val_convs, test_convs
