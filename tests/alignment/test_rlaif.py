"""
Unit tests for AIFeedbackGenerator, RLAIFPreferenceGenerator, and RLAIFQualityFilter.
"""

import unittest
from nysi.alignment.ai_feedback import AIFeedbackGenerator
from nysi.alignment.rlaif_dataset import RLAIFPreferenceGenerator
from nysi.alignment.rlaif_quality import RLAIFQualityFilter


class TestRLAIF(unittest.TestCase):

    def test_ai_feedback_generator(self) -> None:
        fb = AIFeedbackGenerator.evaluate_response("What is 2+2?", "2+2 is 4 step by step because maths.")
        self.assertGreater(fb.overall_score, 0.5)
        self.assertGreater(fb.correctness, 0.5)

    def test_rlaif_pair_generation_and_filtering(self) -> None:
        prompt = "Explain gravity"
        resp_a = "Gravity is a fundamental force attracting mass to mass."
        resp_b = "It pulls stuff down."

        pair = RLAIFPreferenceGenerator.generate_pair(prompt, resp_a, resp_b, seed=42)
        self.assertIsNotNone(pair)
        if pair:
            self.assertEqual(pair.chosen, resp_a)
            self.assertGreater(pair.preference_margin, 0.0)

            valid, report = RLAIFQualityFilter.filter_pairs([pair])
            self.assertEqual(len(valid), 1)
            self.assertEqual(report.quality_status, "PASS")


if __name__ == "__main__":
    unittest.main()
