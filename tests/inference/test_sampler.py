"""
Comprehensive Unit & Integration Tests for Sampler (Greedy, Temp, Top-K, Top-P, Repetition Penalty).
"""

import unittest
import numpy as np

from nysi.inference.generation import GenerationConfig
from nysi.inference.sampler import Sampler


class TestSampler(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_1_greedy_selects_argmax(self) -> None:
        config = GenerationConfig(do_sample=False)
        sampler = Sampler(config)
        logits = np.array([1.2, 4.7, 2.1, 0.3])
        token = sampler.sample(logits)
        self.assertEqual(token, 1)

    def test_2_temperature_1_preserves_logits(self) -> None:
        config = GenerationConfig(temperature=1.0)
        sampler = Sampler(config)
        logits = np.array([1.0, 2.0, 3.0])
        scaled = sampler.apply_temperature(logits.copy(), 1.0)
        np.testing.assert_array_equal(scaled, logits)

    def test_3_lower_temperature_sharpens_distribution(self) -> None:
        config = GenerationConfig(temperature=0.1)
        sampler = Sampler(config)
        logits = np.array([1.0, 2.0, 3.0])
        scaled = sampler.apply_temperature(logits.copy(), 0.1)
        # Scaled values are 10x larger, making Softmax distribution much sharper
        np.testing.assert_array_equal(scaled, np.array([10.0, 20.0, 30.0]))

    def test_4_higher_temperature_flattens_distribution(self) -> None:
        config = GenerationConfig(temperature=10.0)
        sampler = Sampler(config)
        logits = np.array([10.0, 20.0, 30.0])
        scaled = sampler.apply_temperature(logits.copy(), 10.0)
        np.testing.assert_array_equal(scaled, np.array([1.0, 2.0, 3.0]))

    def test_5_invalid_temperature_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            GenerationConfig(temperature=0.0)
        with self.assertRaises(ValueError):
            GenerationConfig(temperature=-1.0)

    def test_6_top_k_masks_outside_top_k(self) -> None:
        config = GenerationConfig(top_k=2)
        sampler = Sampler(config)
        logits = np.array([1.0, 5.0, 2.0, 8.0])
        filtered = sampler.apply_top_k(logits.copy(), top_k=2)
        # Keep 5.0 and 8.0 (indices 1, 3); mask indices 0 and 2 with -1e9
        self.assertEqual(filtered[1], 5.0)
        self.assertEqual(filtered[3], 8.0)
        self.assertLess(filtered[0], -1e8)
        self.assertLess(filtered[2], -1e8)

    def test_7_top_k_1_equals_greedy(self) -> None:
        config = GenerationConfig(top_k=1, do_sample=True)
        sampler = Sampler(config)
        logits = np.array([1.0, 5.0, 2.0, 8.0])
        token = sampler.sample(logits)
        self.assertEqual(token, 3)

    def test_8_top_k_greater_than_vocab_size_keeps_all(self) -> None:
        config = GenerationConfig(top_k=100)
        sampler = Sampler(config)
        logits = np.array([1.0, 5.0, 2.0, 8.0])
        filtered = sampler.apply_top_k(logits.copy(), top_k=100)
        np.testing.assert_array_equal(filtered, logits)

    def test_9_top_p_masks_low_probability_tokens(self) -> None:
        config = GenerationConfig(top_p=0.8)
        sampler = Sampler(config)
        logits = np.array([10.0, 1.0, 0.1, 0.01])
        filtered = sampler.apply_top_p(logits.copy(), top_p=0.8)
        # Highest logit 10.0 takes >80% probability mass, so index 0 is kept, lower logits masked
        self.assertEqual(filtered[0], 10.0)
        self.assertLess(filtered[1], -1e8)

    def test_10_top_p_1_preserves_all(self) -> None:
        config = GenerationConfig(top_p=1.0)
        sampler = Sampler(config)
        logits = np.array([10.0, 1.0, 0.1])
        filtered = sampler.apply_top_p(logits.copy(), top_p=1.0)
        np.testing.assert_array_equal(filtered, logits)

    def test_11_invalid_top_p_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            GenerationConfig(top_p=0.0)
        with self.assertRaises(ValueError):
            GenerationConfig(top_p=1.5)

    def test_12_repetition_penalty_modifies_repeated_token_logits(self) -> None:
        config = GenerationConfig(repetition_penalty=2.0)
        sampler = Sampler(config)
        logits = np.array([2.0, -4.0, 5.0])
        gen_tokens = [0, 1]

        penalized = sampler.apply_repetition_penalty(logits.copy(), gen_tokens)
        # Token 0 (pos logit 2.0): 2.0 / 2.0 = 1.0
        # Token 1 (neg logit -4.0): -4.0 * 2.0 = -8.0
        # Token 2 (unseen): 5.0
        self.assertEqual(penalized[0], 1.0)
        self.assertEqual(penalized[1], -8.0)
        self.assertEqual(penalized[2], 5.0)

    def test_13_unseen_tokens_unaffected_by_repetition_penalty(self) -> None:
        config = GenerationConfig(repetition_penalty=1.5)
        sampler = Sampler(config)
        logits = np.array([2.0, 3.0, 4.0])
        penalized = sampler.apply_repetition_penalty(logits.copy(), generated_token_ids=[0])
        self.assertEqual(penalized[1], 3.0)
        self.assertEqual(penalized[2], 4.0)

    def test_14_sampling_with_identical_seed_is_deterministic(self) -> None:
        c1 = GenerationConfig(do_sample=True, seed=42)
        c2 = GenerationConfig(do_sample=True, seed=42)

        s1 = Sampler(c1)
        s2 = Sampler(c2)

        logits = np.array([1.0, 2.0, 3.0, 4.0])
        t1 = [s1.sample(logits) for _ in range(10)]
        t2 = [s2.sample(logits) for _ in range(10)]

        self.assertEqual(t1, t2)


if __name__ == "__main__":
    unittest.main()
