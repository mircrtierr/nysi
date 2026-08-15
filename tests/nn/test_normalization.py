"""
Comprehensive Unit & Integration Tests for Layer Normalization (LayerNorm).
"""

import unittest
import numpy as np

from nysi.nn.embeddings import Embedding
from nysi.nn.grad_check import check_gradient
from nysi.nn.losses import MSELoss
from nysi.nn.multi_head_attention import MultiHeadSelfAttention
from nysi.nn.normalization import LayerNorm
from nysi.nn.positional import SinusoidalPositionalEncoding
from nysi.nn.sequential import Sequential
from nysi.tokenizer import BPETokenizer


class TestLayerNorm(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_1_initialization(self) -> None:
        ln = LayerNorm(normalized_shape=16, eps=1e-5)
        self.assertEqual(ln.normalized_shape, 16)
        self.assertEqual(ln.eps, 1e-5)
        np.testing.assert_array_equal(ln.gamma.data, np.ones(16))
        np.testing.assert_array_equal(ln.beta.data, np.zeros(16))

    def test_2_parameter_shapes(self) -> None:
        ln = LayerNorm(normalized_shape=12)
        params = ln.parameters()
        self.assertEqual(len(params), 2)  # gamma, beta
        self.assertEqual(ln.gamma.data.shape, (12,))
        self.assertEqual(ln.beta.data.shape, (12,))

    def test_3_2d_input(self) -> None:
        ln = LayerNorm(normalized_shape=8)
        X = np.random.randn(5, 8)
        output = ln.forward(X)
        self.assertEqual(output.shape, (5, 8))

    def test_4_3d_input(self) -> None:
        ln = LayerNorm(normalized_shape=8)
        X = np.random.randn(3, 5, 8)
        output = ln.forward(X)
        self.assertEqual(output.shape, (3, 5, 8))

    def test_5_output_shape_preservation(self) -> None:
        ln = LayerNorm(normalized_shape=10)
        X_2d = np.random.randn(4, 10)
        X_3d = np.random.randn(2, 4, 10)
        self.assertEqual(ln.forward(X_2d).shape, X_2d.shape)
        self.assertEqual(ln.forward(X_3d).shape, X_3d.shape)

    def test_6_zero_mean_after_normalization(self) -> None:
        """Verifies mean across final dimension is approximately 0.0 for every token."""
        ln = LayerNorm(normalized_shape=16)
        X = np.random.randn(4, 16) * 10.0 + 5.0
        output = ln.forward(X)
        token_means = np.mean(output, axis=-1)
        np.testing.assert_allclose(token_means, np.zeros(4), atol=1e-6)

    def test_7_unit_variance_before_affine(self) -> None:
        """Verifies variance across final dimension is approximately 1.0 before gamma/beta scaling."""
        ln = LayerNorm(normalized_shape=100)
        X = np.random.randn(4, 100) * 5.0
        _ = ln.forward(X)
        token_vars = np.var(ln.last_x_hat, axis=-1)
        np.testing.assert_allclose(token_vars, np.ones(4), atol=1e-3)

    def test_8_identity_behavior(self) -> None:
        """With gamma=1 and beta=0, output equals normalized X_hat."""
        ln = LayerNorm(normalized_shape=8)
        X = np.random.randn(4, 8)
        output = ln.forward(X)
        np.testing.assert_allclose(output, ln.last_x_hat)

    def test_9_affine_transformation(self) -> None:
        """Verifies Y = gamma * X_hat + beta."""
        ln = LayerNorm(normalized_shape=4)
        ln.gamma.data = np.array([2.0, 0.5, -1.0, 3.0])
        ln.beta.data = np.array([1.0, -2.0, 0.0, 5.0])

        X = np.random.randn(3, 4)
        output = ln.forward(X)

        expected = ln.gamma.data * ln.last_x_hat + ln.beta.data
        np.testing.assert_allclose(output, expected)

    def test_10_tokens_normalized_independently(self) -> None:
        """Verifies that normalizing token i is independent of token j."""
        ln = LayerNorm(normalized_shape=4)
        x0 = np.array([[1.0, 2.0, 3.0, 4.0]])
        x1 = np.array([[100.0, 200.0, 300.0, 400.0]])
        X_combined = np.vstack([x0, x1])

        out_single_0 = ln.forward(x0)
        out_combined = ln.forward(X_combined)

        np.testing.assert_allclose(out_combined[0:1], out_single_0)

    def test_11_batches_independent(self) -> None:
        """Verifies no cross-batch element leakage during LayerNorm."""
        ln = LayerNorm(normalized_shape=4)
        b0 = np.random.randn(2, 4)
        b1 = np.random.randn(2, 4)
        X_batched = np.stack([b0, b1], axis=0)

        out_0 = ln.forward(b0)
        out_batched = ln.forward(X_batched)

        np.testing.assert_allclose(out_batched[0], out_0)

    def test_12_epsilon_numerical_stability(self) -> None:
        """Constant zero-variance input does not cause division by zero or NaN."""
        ln = LayerNorm(normalized_shape=4, eps=1e-5)
        X_constant = np.zeros((3, 4))  # Variance is exact zero
        output = ln.forward(X_constant)

        self.assertFalse(np.isnan(output).any())
        self.assertFalse(np.isinf(output).any())

    def test_13_invalid_normalized_dimensions_raise_value_error(self) -> None:
        ln = LayerNorm(normalized_shape=8)
        with self.assertRaises(ValueError):
            ln.forward(np.random.randn(4, 16))  # 16 != 8
        with self.assertRaises(ValueError):
            LayerNorm(normalized_shape=0)

    def test_14_16_gradient_finite_difference_verification(self) -> None:
        """
        Verifies analytical LayerNorm gradients (gamma, beta, and input X)
        against finite-difference numerical gradients (relative error < 1e-5).
        """
        ln = LayerNorm(normalized_shape=4)
        loss_fn = MSELoss()
        X = np.random.default_rng(42).normal(size=(3, 4))
        Y_target = np.random.default_rng(43).normal(size=(3, 4))

        passed, errors = check_gradient(ln, loss_fn, X, Y_target, eps=1e-7, threshold=1e-5)
        self.assertTrue(passed, f"LayerNorm gradient check failed. Max Rel Error: {max(errors):.2e}")
        self.assertLess(max(errors), 1e-5)

    def test_17_full_pipeline_integration(self) -> None:
        """
        Full integration test verifying:
        Text -> Tokenizer -> Embedding -> Positional Encoding -> Multi-Head Attention -> LayerNorm.
        """
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI LayerNorm deep learning architecture!")

        text = "Hello NYSI"
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        emb = Embedding(num_embeddings=len(tokenizer.vocab), embedding_dim=16, seed=42)
        pe = SinusoidalPositionalEncoding(embedding_dim=16, max_len=100)
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4, seed=43, causal=True)
        ln = LayerNorm(normalized_shape=16)

        model = Sequential([emb, pe, mha, ln])
        output = model.forward(token_ids)

        self.assertEqual(output.shape, (len(token_ids), 16))
        self.assertFalse(np.isnan(output).any())
        token_means = np.mean(output, axis=-1)
        np.testing.assert_allclose(token_means, np.zeros(len(token_ids)), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
