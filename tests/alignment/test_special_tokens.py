"""
Unit tests for AlignmentSpecialToken and extend_model_vocabulary helper.
"""

import unittest
from nysi.alignment.special_tokens import AlignmentSpecialToken, extend_model_vocabulary
from nysi.nn.language_model import TransformerLanguageModel


class TestSpecialTokens(unittest.TestCase):

    def test_special_token_constants(self) -> None:
        self.assertEqual(AlignmentSpecialToken.PAD, "<PAD>")
        self.assertEqual(AlignmentSpecialToken.BOS, "<BOS>")
        self.assertEqual(AlignmentSpecialToken.EOS, "<EOS>")
        self.assertEqual(AlignmentSpecialToken.SYSTEM, "<SYSTEM>")

    def test_extend_model_vocabulary_safely(self) -> None:
        model = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)
        old_embed_w = model.embedding.weight.data.copy()

        extend_model_vocabulary(model, new_vocab_size=300, seed=42)

        self.assertEqual(model.vocab_size, 300)
        self.assertEqual(model.embedding.weight.data.shape, (300, 16))

        # Check existing parameters preserved
        import numpy as np
        np.testing.assert_array_equal(model.embedding.weight.data[:256], old_embed_w)


if __name__ == "__main__":
    unittest.main()
