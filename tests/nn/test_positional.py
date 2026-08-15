"""
Unit & Integration Tests for Positional Encoding Layers.
"""

import unittest
import numpy as np

from nysi.nn.embeddings import Embedding
from nysi.nn.grad_check import check_gradient
from nysi.nn.losses import MSELoss
from nysi.nn.optimizers import SGD
from nysi.nn.positional import LearnedPositionalEncoding, SinusoidalPositionalEncoding
from nysi.nn.sequential import Sequential
from nysi.tokenizer import BPETokenizer


class TestPositionalEncoding(unittest.TestCase):

    def test_sinusoidal_formula_correctness(self) -> None:
        pe_layer = SinusoidalPositionalEncoding(embedding_dim=4, max_len=10)
        # Position 0: sin(0) = 0, cos(0) = 1
        self.assertAlmostEqual(pe_layer.pe[0, 0], 0.0)
        self.assertAlmostEqual(pe_layer.pe[0, 1], 1.0)
        self.assertAlmostEqual(pe_layer.pe[0, 2], 0.0)
        self.assertAlmostEqual(pe_layer.pe[0, 3], 1.0)

    def test_sinusoidal_shapes_2d_and_3d(self) -> None:
        pe_layer = SinusoidalPositionalEncoding(embedding_dim=16, max_len=100)

        # 2D Input: (sequence_length, embedding_dim)
        x2d = np.zeros((10, 16))
        y2d = pe_layer.forward(x2d)
        self.assertEqual(y2d.shape, (10, 16))

        # 3D Input: (batch_size, sequence_length, embedding_dim)
        x3d = np.zeros((4, 10, 16))
        y3d = pe_layer.forward(x3d)
        self.assertEqual(y3d.shape, (4, 10, 16))

        # Output should equal positional encoding matrix added to zero input
        np.testing.assert_allclose(y2d, pe_layer.pe[:10])
        np.testing.assert_allclose(y3d[0], pe_layer.pe[:10])
        np.testing.assert_allclose(y3d[1], pe_layer.pe[:10])

    def test_sinusoidal_straight_through_gradient(self) -> None:
        pe_layer = SinusoidalPositionalEncoding(embedding_dim=8, max_len=50)
        grad_out = np.random.randn(5, 8)
        grad_in = pe_layer.backward(grad_out)
        np.testing.assert_array_equal(grad_in, grad_out)
        self.assertEqual(len(pe_layer.parameters()), 0)

    def test_sequence_length_exceeded_raises_error(self) -> None:
        pe_layer = SinusoidalPositionalEncoding(embedding_dim=8, max_len=10)
        x_too_long = np.zeros((15, 8))
        with self.assertRaises(ValueError):
            pe_layer.forward(x_too_long)

    def test_dimension_mismatch_raises_error(self) -> None:
        pe_layer = SinusoidalPositionalEncoding(embedding_dim=8, max_len=50)
        x_wrong_dim = np.zeros((10, 16))
        with self.assertRaises(ValueError):
            pe_layer.forward(x_wrong_dim)

    def test_learned_positional_encoding_forward_and_backward(self) -> None:
        learned_pe = LearnedPositionalEncoding(max_len=50, embedding_dim=16, seed=42)
        self.assertEqual(len(learned_pe.parameters()), 1)

        x = np.zeros((2, 10, 16))
        y = learned_pe.forward(x)
        self.assertEqual(y.shape, (2, 10, 16))

        grad_out = np.ones((2, 10, 16))
        learned_pe.backward(grad_out)
        self.assertIsNotNone(learned_pe.pe_table.weight.grad)

        # In backward, batch of 2 ones accumulates to 2.0 for each position 0..9
        np.testing.assert_allclose(learned_pe.pe_table.weight.grad[:10], 2.0)

    def test_learned_pe_numerical_gradient_checking(self) -> None:
        learned_pe = LearnedPositionalEncoding(max_len=10, embedding_dim=4, seed=42)
        loss_fn = MSELoss()
        X = np.random.default_rng(42).normal(size=(5, 4))
        Y_target = np.random.default_rng(43).normal(size=(5, 4))

        passed, errors = check_gradient(learned_pe, loss_fn, X, Y_target, eps=1e-5, threshold=1e-5)
        self.assertTrue(passed, f"Learned PE gradient check failed: {errors}")
        self.assertLess(max(errors), 1e-5)

    def test_full_pipeline_tokenizer_embedding_positional(self) -> None:
        """
        Integration test verifying:
        Text -> Byte-Level BPE Tokenizer -> Token IDs -> Embedding -> Sinusoidal PE -> Representation.
        """
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI deep learning world!")

        text = "Hello NYSI"
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        emb = Embedding(num_embeddings=len(tokenizer.vocab), embedding_dim=16, seed=42)
        pe = SinusoidalPositionalEncoding(embedding_dim=16, max_len=100)

        model = Sequential([emb, pe])
        final_representation = model.forward(token_ids)

        self.assertEqual(final_representation.shape, (len(token_ids), 16))
        self.assertFalse(np.isnan(final_representation).any())


if __name__ == "__main__":
    unittest.main()
