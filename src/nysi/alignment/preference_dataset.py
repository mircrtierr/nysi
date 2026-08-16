"""
17L — Preference Dataset Loader and Pairwise Splitter.
"""

from dataclasses import asdict, dataclass
import json
import random
from typing import Any


@dataclass
class PreferenceExample:
    prompt: str
    chosen: str
    rejected: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PreferenceDataset:
    """
    Manages pairwise preference datasets (prompt, chosen, rejected) for DPO and Reward Model training.
    """

    def __init__(self, examples: list[PreferenceExample] | None = None) -> None:
        self.examples: list[PreferenceExample] = examples if examples is not None else []

    def __len__(self) -> int:
        return len(self.examples)

    def add(self, prompt: str, chosen: str, rejected: str) -> None:
        self.examples.append(PreferenceExample(prompt=prompt, chosen=chosen, rejected=rejected))

    def shuffle(self, seed: int = 42) -> None:
        """Shuffles dataset deterministically."""
        rng = random.Random(seed)
        rng.shuffle(self.examples)

    def split(self, train_ratio: float = 0.8) -> tuple["PreferenceDataset", "PreferenceDataset"]:
        """Splits dataset into train and validation datasets."""
        split_idx = int(len(self.examples) * train_ratio)
        train_ds = PreferenceDataset(self.examples[:split_idx])
        val_ds = PreferenceDataset(self.examples[split_idx:])
        return train_ds, val_ds

    def to_json(self) -> str:
        data = [e.to_dict() for e in self.examples]
        return json.dumps(data, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "PreferenceDataset":
        data = json.loads(json_str)
        examples = [PreferenceExample(**item) for item in data]
        return cls(examples)
