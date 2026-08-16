"""
Unit tests for safe model loading, checkpoint compatibility, and evaluation mode enforcement.
"""

import os
import shutil
import tempfile
import unittest
from nysi.inference.model_loader import CheckpointError, load_model_and_tokenizer
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer
from nysi.training.checkpoint import save_training_checkpoint


class TestModelLoader(unittest.TestCase):

    def test_load_model_and_tokenizer_success_and_eval_mode(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            vocab_size = 256
            tokenizer = BPETokenizer(vocab_size=vocab_size)
            tokenizer.train(["Hello model loader test."], vocab_size=vocab_size)

            model = TransformerLanguageModel(vocab_size=len(tokenizer.vocab), d_model=16, num_heads=2, num_layers=1, seed=42)
            ckpt_path = os.path.join(temp_dir, "model.pkl")
            save_training_checkpoint(ckpt_path, model=model, optimizer=None)

            loaded_model, loaded_tok = load_model_and_tokenizer(
                ckpt_path,
                default_vocab_size=len(tokenizer.vocab),
                d_model=16,
                num_heads=2,
                num_layers=1,
            )

            self.assertFalse(loaded_model.training)
            self.assertEqual(loaded_model.vocab_size, len(loaded_tok.vocab))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_load_model_missing_file_raises_error(self) -> None:
        with self.assertRaises(CheckpointError):
            load_model_and_tokenizer("non_existent_file.pkl")


if __name__ == "__main__":
    unittest.main()
