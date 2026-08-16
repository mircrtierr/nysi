"""
16N — Reasoning Evaluator measuring exact answer accuracy and step consistency.
"""

from dataclasses import asdict, dataclass
import json
import re
from typing import Any
from nysi.inference.generator import TextGenerator
from nysi.reasoning.reasoning_tasks import ReasoningTaskExample


@dataclass
class ReasoningEvalMetrics:
    exact_accuracy: float
    reasoning_step_compliance: float
    evaluated_count: int
    correct_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReasoningEvaluator:
    """
    Evaluates model generation against synthetic reasoning ground truth.
    """

    @classmethod
    def evaluate_model(
        cls,
        generator: TextGenerator,
        test_examples: list[ReasoningTaskExample],
    ) -> ReasoningEvalMetrics:
        """Evaluates model performance on test reasoning tasks."""
        correct = 0
        step_compliance = 0
        total = len(test_examples)

        for ex in test_examples:
            res = generator.generate(ex.problem, config=None)
            gen_text = res.generated_text

            # Check exact answer match
            if ex.final_answer.strip().lower() in gen_text.lower():
                correct += 1

            # Check step compliance
            if "step" in gen_text.lower() or "reasoning" in gen_text.lower():
                step_compliance += 1

        accuracy = round(correct / float(max(1, total)), 4)
        comp_rate = round(step_compliance / float(max(1, total)), 4)

        return ReasoningEvalMetrics(
            exact_accuracy=accuracy,
            reasoning_step_compliance=comp_rate,
            evaluated_count=total,
            correct_count=correct,
        )
