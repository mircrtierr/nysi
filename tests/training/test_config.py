"""
Unit tests for PretrainingConfig validation and JSON save/load.
"""

import shutil
import tempfile
import unittest
from nysi.training.config import PretrainingConfig


class TestConfig(unittest.TestCase):

    def test_default_config_valid(self) -> None:
        cfg = PretrainingConfig()
        self.assertEqual(cfg.vocab_size, 300)
        self.assertEqual(cfg.d_model, 16)
        self.assertFalse(cfg.tie_embeddings)

    def test_invalid_d_model_num_heads_raises_error(self) -> None:
        with self.assertRaises(ValueError):
            PretrainingConfig(d_model=15, num_heads=4)

    def test_save_load_json_roundtrip(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            cfg = PretrainingConfig(d_model=32, num_heads=4, tie_embeddings=True)
            cfg_path = f"{temp_dir}/config.json"
            cfg.save_json(cfg_path)

            loaded_cfg = PretrainingConfig.load_json(cfg_path)
            self.assertEqual(loaded_cfg.d_model, 32)
            self.assertTrue(loaded_cfg.tie_embeddings)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
