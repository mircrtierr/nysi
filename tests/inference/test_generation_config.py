"""
Unit tests for GenerationConfig data structure, validations, and JSON serialization.
"""

import json
import os
import shutil
import tempfile
import unittest
from nysi.inference.generation_config import GenerationConfig


class TestGenerationConfig(unittest.TestCase):

    def test_generation_config_default_and_validation(self) -> None:
        cfg = GenerationConfig()
        self.assertEqual(cfg.max_new_tokens, 20)
        self.assertEqual(cfg.temperature, 1.0)
        self.assertTrue(cfg.do_sample)

        # Invalid temperature <= 0
        with self.assertRaises(ValueError):
            GenerationConfig(temperature=0.0)

        # Invalid top_p > 1.0 or <= 0
        with self.assertRaises(ValueError):
            GenerationConfig(top_p=1.5)
        with self.assertRaises(ValueError):
            GenerationConfig(top_p=0.0)

        # Invalid min_new_tokens > max_new_tokens
        with self.assertRaises(ValueError):
            GenerationConfig(min_new_tokens=50, max_new_tokens=20)

        # Invalid repetition_penalty < 1.0
        with self.assertRaises(ValueError):
            GenerationConfig(repetition_penalty=0.5)

    def test_generation_config_json_serialization(self) -> None:
        cfg = GenerationConfig(
            max_new_tokens=50,
            temperature=0.7,
            top_k=20,
            top_p=0.9,
            repetition_penalty=1.2,
            seed=42,
        )

        temp_dir = tempfile.mkdtemp()
        try:
            json_path = os.path.join(temp_dir, "config.json")
            cfg.save_json(json_path)

            loaded_cfg = GenerationConfig.load_json(json_path)
            self.assertEqual(loaded_cfg.max_new_tokens, 50)
            self.assertEqual(loaded_cfg.temperature, 0.7)
            self.assertEqual(loaded_cfg.top_k, 20)
            self.assertEqual(loaded_cfg.top_p, 0.9)
            self.assertEqual(loaded_cfg.repetition_penalty, 1.2)
            self.assertEqual(loaded_cfg.seed, 42)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
