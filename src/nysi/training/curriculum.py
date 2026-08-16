"""
18H — Curriculum Learning Scheduler & Progressive Difficulty Dataset Filter.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any, List
from nysi.reasoning.reasoning_tasks import ReasoningTaskExample


@dataclass
class CurriculumConfig:
    stages: list[str] = ("EASY", "MEDIUM", "HARD", "EXPERT")
    stage_boundaries: list[int] = (100, 300, 600)
    mode: str = "progressive"  # progressive, random, mixed

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CurriculumScheduler:
    """
    Schedules training dataset progression across EASY, MEDIUM, HARD, and EXPERT difficulty tiers.
    """

    def __init__(self, config: CurriculumConfig | None = None) -> None:
        self.config = config if config is not None else CurriculumConfig()

    def get_current_stage(self, step: int) -> str:
        """Determines active curriculum difficulty stage for current training step."""
        if self.config.mode == "random":
            return "MIXED"

        boundaries = self.config.stage_boundaries
        if step < boundaries[0]:
            return self.config.stages[0]  # EASY
        elif len(boundaries) > 1 and step < boundaries[1]:
            return self.config.stages[1]  # MEDIUM
        elif len(boundaries) > 2 and step < boundaries[2]:
            return self.config.stages[2]  # HARD
        else:
            return self.config.stages[3]  # EXPERT

    def filter_dataset(
        self,
        dataset: list[ReasoningTaskExample],
        step: int,
    ) -> list[ReasoningTaskExample]:
        """Filters dataset to include tasks matching or below current difficulty stage."""
        stage = self.get_current_stage(step)
        if stage == "MIXED":
            return dataset

        diff_map = {"EASY": 1, "MEDIUM": 2, "HARD": 3, "EXPERT": 4}
        max_diff = diff_map.get(stage, 4)

        return [ex for ex in dataset if ex.difficulty <= max_diff]
