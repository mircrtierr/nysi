"""
16L — Reasoning Data Quality Control Filter.
"""

from nysi.reasoning.reasoning_tasks import ReasoningTaskExample


class ReasoningQualityFilter:
    """
    Validates synthetic reasoning task quality and mathematical answer correctness without eval().
    """

    @classmethod
    def validate_example(cls, example: ReasoningTaskExample) -> bool:
        """Validates that reasoning example has non-empty fields and correct answer."""
        if not example.problem or not example.final_answer or not example.reasoning_steps:
            return False

        # Safe verification for arithmetic tasks
        if example.task_type == "arithmetic" and "+" in example.problem:
            try:
                parts = example.problem.replace("What is ", "").replace("?", "").split("+")
                a, b = int(parts[0].strip()), int(parts[1].strip())
                expected = str(a + b)
                return example.final_answer.strip() == expected
            except Exception:
                return False

        return True

    @classmethod
    def filter_dataset(cls, dataset: list[ReasoningTaskExample]) -> list[ReasoningTaskExample]:
        """Filters dataset keeping only valid examples."""
        return [ex for ex in dataset if cls.validate_example(ex)]
