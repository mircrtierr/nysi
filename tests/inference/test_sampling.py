"""
Unit tests for modular sampling functions: greedy_sample, temperature_scale, top_k_filter,
top_p_filter, apply_repetition_penalty, and sample_from_logits.
"""

import unittest
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.sampling import (
    apply_repetition_penalty,
    greedy_sample,
    sample_from_logits,
    temperature_scale,
    top_k_filter,
    top_p_filter,
)


class TestSampling(unittest.TestCase):

    def test_greedy_sample(self) -> None:
        logits = np.array([0.1, 2.5, -1.0, 0.8])
        self.assertEqual(greedy_sample(logits), 1)

    def test_temperature_scale(self) -> None:
        logits = np.array([2.0, 4.0])
        scaled = temperature_scale(logits, temperature=2.0)
        np.testing.assert_array_equal(scaled, np.array([1.0, 2.0]))

    def test_top_k_filter(self) -> None:
        logits = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
        filtered = top_k_filter(logits, k=2)
        # Top 2 are 5.0 (idx 1) and 4.0 (idx 4)
        self.assertEqual(filtered[1], 5.0)
        self.assertEqual(filtered[4], 4.0)
        self.assertEqual(filtered[0], -1e9)
        self.assertEqual(filtered[2], -1e9)

    def test_top_p_filter(self) -> None:
        logits = np.array([10.0, 1.0, 0.1, 0.01])
        filtered = top_p_filter(logits, p=0.9)
        self.assertEqual(filtered[0], 10.0)
        # Tokens with tiny probability mass should be masked to -1e9
        self.assertEqual(filtered[3], -1e9)

    def test_apply_repetition_penalty(self) -> None:
        logits = np.array([2.0, -2.0, 1.0])
        penalized = apply_repetition_penalty(logits, generated_tokens=[0, 1], penalty=2.0)
        # Positive logit 2.0 / 2.0 = 1.0
        self.assertEqual(penalized[0], 1.0)
        # Negative logit -2.0 * 2.0 = -4.0
        self.assertEqual(penalized[1], -4.0)
        # Unpenalized token 2 remains 1.0
        self.assertEqual(penalized[2], 1.0)

    def test_sample_from_logits_degenerate_and_nan_stability(self) -> None:
        cfg = GenerationConfig(seed=42)
        # Logits with NaNs or negative infinities
        logits_nan = np.array([np.nan, -1e9, 10.0, -1e9])
        token_id = sample_from_logits(logits_nan, cfg)
        self.assertIsInstance(token_id, int)
        self.assertGreaterEqual(token_id, 0)
        self.assertLess(token_id, 4)


if __name__ == "__main__":
    unittest.main()
