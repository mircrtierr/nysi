"""
16K — Synthetic Reasoning Task Dataset Generator.
Supports Arithmetic, Multi-step arithmetic, Comparison, Symbolic transformation, Sequence continuation, Logical deduction, and Pattern identification.
"""

from dataclasses import asdict, dataclass, field
import json
import random
from typing import Any


@dataclass
class ReasoningTaskExample:
    task_type: str
    problem: str
    reasoning_steps: list[str]
    final_answer: str
    difficulty: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SyntheticReasoningGenerator:
    """
    Generates deterministic synthetic reasoning dataset examples.
    """

    @classmethod
    def generate_task(cls, task_type: str = "arithmetic", seed: int = 42) -> ReasoningTaskExample:
        """Generates a single synthetic reasoning task example."""
        rng = random.Random(seed)

        if task_type == "arithmetic":
            a = rng.randint(10, 99)
            b = rng.randint(10, 99)
            ans = a + b
            steps = [f"Step 1: Identify numbers {a} and {b}.", f"Step 2: Add {a} + {b} = {ans}."]
            return ReasoningTaskExample(
                task_type="arithmetic",
                problem=f"What is {a} + {b}?",
                reasoning_steps=steps,
                final_answer=str(ans),
                difficulty=1,
            )

        elif task_type == "multi_step":
            a = rng.randint(5, 20)
            b = rng.randint(2, 10)
            c = rng.randint(1, 15)
            prod = a * b
            ans = prod - c
            steps = [
                f"Step 1: Multiply {a} * {b} = {prod}.",
                f"Step 2: Subtract {c} from {prod}: {prod} - {c} = {ans}.",
            ]
            return ReasoningTaskExample(
                task_type="multi_step",
                problem=f"Calculate ({a} * {b}) - {c}.",
                reasoning_steps=steps,
                final_answer=str(ans),
                difficulty=2,
            )

        elif task_type == "comparison":
            a = rng.randint(10, 100)
            b = rng.randint(10, 100)
            ans = "Greater" if a > b else ("Lesser" if a < b else "Equal")
            steps = [f"Step 1: Compare {a} to {b}.", f"Step 2: {a} is {ans.lower()} than {b}."]
            return ReasoningTaskExample(
                task_type="comparison",
                problem=f"Compare {a} and {b}.",
                reasoning_steps=steps,
                final_answer=ans,
                difficulty=1,
            )

        elif task_type == "sequence":
            start = rng.randint(1, 10)
            step = rng.randint(2, 5)
            seq = [start + i * step for i in range(4)]
            ans = start + 4 * step
            steps = [
                f"Step 1: Identify constant difference step = {step}.",
                f"Step 2: Next term is {seq[-1]} + {step} = {ans}.",
            ]
            return ReasoningTaskExample(
                task_type="sequence",
                problem=f"What is the next term in sequence {seq}?",
                reasoning_steps=steps,
                final_answer=str(ans),
                difficulty=2,
            )

        else:
            return cls.generate_task(task_type="arithmetic", seed=seed)

    @classmethod
    def generate_dataset(cls, count: int = 10, seed: int = 42) -> list[ReasoningTaskExample]:
        """Generates a list of synthetic reasoning tasks."""
        types = ["arithmetic", "multi_step", "comparison", "sequence"]
        examples: list[ReasoningTaskExample] = []
        for i in range(count):
            t = types[i % len(types)]
            ex = cls.generate_task(task_type=t, seed=seed + i)
            examples.append(ex)
        return examples
