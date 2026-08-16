"""
Unit tests for SelfPlayGenerator, FeedbackCyclePipeline, and SelfImprovementManager.
"""

import unittest
from nysi.alignment.feedback_cycle import FeedbackCyclePipeline
from nysi.alignment.improvement import SelfImprovementManager
from nysi.alignment.self_play import SelfPlayGenerator


class TestSelfPlay(unittest.TestCase):

    def test_self_play_generator(self) -> None:
        cand_a, cand_b = SelfPlayGenerator.generate_candidates("Explain gravity", seed=42)
        self.assertIn("gravity", cand_a)
        self.assertIn("gravity", cand_b)
        self.assertNotEqual(cand_a, cand_b)

    def test_self_improvement_manager_iterations(self) -> None:
        mgr = SelfImprovementManager(max_iterations=2, seed=42)
        prompts = ["Explain quantum computing step by step", "What is 2+2?"]

        rep1 = mgr.execute_iteration(prompts)
        self.assertEqual(rep1.iteration_step, 1)
        self.assertGreater(rep1.total_dataset_size, 0)

        rep2 = mgr.execute_iteration(prompts)
        self.assertEqual(rep2.iteration_step, 2)
        self.assertGreater(rep2.total_dataset_size, rep1.total_dataset_size)


if __name__ == "__main__":
    unittest.main()
