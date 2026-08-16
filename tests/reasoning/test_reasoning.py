"""
Unit tests for Reasoning Task Generator, Quality Filter, SFT Dataset, and Evaluator.
"""

import unittest
from nysi.reasoning.dataset import ReasoningFormat, ReasoningSFTDataset
from nysi.reasoning.quality import ReasoningQualityFilter
from nysi.reasoning.reasoning_tasks import SyntheticReasoningGenerator


class TestReasoning(unittest.TestCase):

    def test_synthetic_reasoning_generator(self) -> None:
        ex = SyntheticReasoningGenerator.generate_task("arithmetic", seed=42)
        self.assertEqual(ex.task_type, "arithmetic")
        self.assertIn("+", ex.problem)
        self.assertGreater(len(ex.reasoning_steps), 0)

    def test_reasoning_quality_filter(self) -> None:
        ex_valid = SyntheticReasoningGenerator.generate_task("arithmetic", seed=42)
        self.assertTrue(ReasoningQualityFilter.validate_example(ex_valid))

    def test_reasoning_sft_dataset_format(self) -> None:
        ex = SyntheticReasoningGenerator.generate_task("multi_step", seed=42)
        msgs_a = ReasoningSFTDataset.convert_to_sft(ex, format_type=ReasoningFormat.FORMAT_A)
        self.assertEqual(len(msgs_a), 3)
        self.assertIn("Final Answer:", msgs_a[2].content)


if __name__ == "__main__":
    unittest.main()
