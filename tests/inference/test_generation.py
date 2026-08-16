"""
Comprehensive Unit & Integration Tests for GenerationConfig.
"""

import unittest
from nysi.inference.generation import GenerationConfig


class TestGenerationConfig(unittest.TestCase):

    def test_default_config_valid(self) -> None:
        config = GenerationConfig()
        self.assertEqual(config.max_new_tokens, 20)
        self.assertEqual(config.temperature, 1.0)
        self.assertTrue(config.do_sample)
        self.assertTrue(config.use_cache)

    def test_invalid_max_new_tokens(self) -> None:
        with self.assertRaises(ValueError):
            GenerationConfig(max_new_tokens=0)
        with self.assertRaises(ValueError):
            GenerationConfig(max_new_tokens=-5)

    def test_invalid_min_new_tokens(self) -> None:
        with self.assertRaises(ValueError):
            GenerationConfig(min_new_tokens=-1)
        with self.assertRaises(ValueError):
            GenerationConfig(max_new_tokens=5, min_new_tokens=10)

    def test_invalid_repetition_penalty(self) -> None:
        with self.assertRaises(ValueError):
            GenerationConfig(repetition_penalty=0.5)


if __name__ == "__main__":
    unittest.main()
