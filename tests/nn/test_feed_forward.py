"""
Comprehensive Unit & Integration Tests for Position-wise Feed-Forward Network (FFN) and GELU Activation.
"""

import unittest
import numpy as np

from nysi.nn.activations import GELU
from nysi.nn.embeddings import Embedding
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.nn.grad_check import check_gradient, compute_numerical_gradient
from nysi.nn.layers import Layer
from nysi.nn.losses import MSELoss
from nysi.nn.multi_head_attention import MultiHeadSelfAttention
from nysi.nn.normalization import LayerNorm
from nysi.nn.positional import SinusoidalPositionalEncoding
from nysi.nn.sequential import Sequential
from nysi.tokenizer import BPETokenizer


class TestGELUActivation(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_gelu_known_values(self) -> None:
        gelu = GELU()
        x = np.array([0.0, 1.0, -1.0])
        out = gelu.forward(x)
        # GELU(0) = 0.0
        self.assertAlmostEqual(out[0], 0.0, places=6)
        # GELU(1.0) approx 0.841192
        self.assertAlmostEqual(out[1], 0.841192, places=4)
        # GELU(-1.0) approx -0.158808
        self.assertAlmostEqual(out[2], -0.158808, places=4)

    def test_gelu_derivative_verification(self) -> None:
        gelu = GELU()
        x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float64)
        _ = gelu.forward(x)
        analytical_grad = gelu.backward(np.ones_like(x))

        # Central finite difference approximation for dGELU/dx
        eps = 1e-7
        num_grad = (gelu.forward(x + eps) - gelu.forward(x - eps)) / (2.0 * eps)

        np.testing.assert_allclose(analytical_grad, num_grad, rtol=1e-5, atol=1e-5)


class TestFeedForwardNetwork(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_1_initialization(self) -> None:
        ffn = FeedForwardNetwork(d_model=16, d_ff=64, seed=42)
        self.assertEqual(ffn.d_model, 16)
        self.assertEqual(ffn.d_ff, 64)

    def test_2_dmodel_validation(self) -> None:
        with self.assertRaises(ValueError):
            FeedForwardNetwork(d_model=0)
        with self.assertRaises(ValueError):
            FeedForwardNetwork(d_model=-8)

    def test_3_dff_validation(self) -> None:
        with self.assertRaises(ValueError):
            FeedForwardNetwork(d_model=16, d_ff=0)
        with self.assertRaises(ValueError):
            FeedForwardNetwork(d_model=16, d_ff=-32)

    def test_4_default_dff(self) -> None:
        ffn = FeedForwardNetwork(d_model=16)
        self.assertEqual(ffn.d_ff, 64)  # 4 * 16

    def test_5_parameter_shapes(self) -> None:
        ffn = FeedForwardNetwork(d_model=12, d_ff=48, seed=42)
        params = ffn.parameters()
        self.assertEqual(len(params), 4)  # W1, b1, W2, b2
        self.assertEqual(ffn.linear1.weights.shape, (12, 48))
        self.assertEqual(ffn.linear1.bias.shape, (48,))
        self.assertEqual(ffn.linear2.weights.shape, (48, 12))
        self.assertEqual(ffn.linear2.bias.shape, (12,))

    def test_6_deterministic_initialization(self) -> None:
        ffn1 = FeedForwardNetwork(d_model=8, seed=123)
        ffn2 = FeedForwardNetwork(d_model=8, seed=123)
        X = np.random.randn(3, 8)
        out1 = ffn1.forward(X)
        out2 = ffn2.forward(X)
        np.testing.assert_array_equal(out1, out2)

    def test_7_2d_forward_shape(self) -> None:
        ffn = FeedForwardNetwork(d_model=16, seed=42)
        X = np.random.randn(5, 16)
        out = ffn.forward(X)
        self.assertEqual(out.shape, (5, 16))

    def test_8_3d_forward_shape(self) -> None:
        ffn = FeedForwardNetwork(d_model=16, seed=42)
        X = np.random.randn(3, 5, 16)
        out = ffn.forward(X)
        self.assertEqual(out.shape, (3, 5, 16))

    def test_9_output_dimension_preservation(self) -> None:
        ffn = FeedForwardNetwork(d_model=8, d_ff=32, seed=42)
        X = np.random.randn(4, 8)
        out = ffn.forward(X)
        self.assertEqual(out.shape[-1], 8)

    def test_12_backward_shape_verification(self) -> None:
        ffn = FeedForwardNetwork(d_model=8, seed=42)
        X_2d = np.random.randn(4, 8)
        _ = ffn.forward(X_2d)
        grad_in_2d = ffn.backward(np.ones((4, 8)))
        self.assertEqual(grad_in_2d.shape, (4, 8))

        X_3d = np.random.randn(2, 4, 8)
        _ = ffn.forward(X_3d)
        grad_in_3d = ffn.backward(np.ones((2, 4, 8)))
        self.assertEqual(grad_in_3d.shape, (2, 4, 8))

    def test_13_14_parameter_and_input_gradient_verification(self) -> None:
        ffn = FeedForwardNetwork(d_model=4, d_ff=16, seed=42)
        ffn.zero_grad()
        X = np.random.randn(3, 4)
        _ = ffn.forward(X)
        grad_X = ffn.backward(np.ones((3, 4)))

        for param in ffn.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(np.any(param.grad != 0))

        self.assertIsNotNone(grad_X)
        self.assertEqual(grad_X.shape, (3, 4))
        self.assertTrue(np.any(grad_X != 0))

    def test_15_19_finite_difference_gradient_checks(self) -> None:
        """
        Verifies analytical FFN gradients (W1, b1, W2, b2, and input X)
        against finite-difference numerical gradients (relative error < 1e-5).
        """
        ffn = FeedForwardNetwork(d_model=4, d_ff=16, seed=42)
        loss_fn = MSELoss()
        X = np.random.default_rng(42).normal(size=(3, 4))
        Y_target = np.random.default_rng(43).normal(size=(3, 4))

        passed, errors = check_gradient(ffn, loss_fn, X, Y_target, eps=1e-7, threshold=1e-5)
        self.assertTrue(passed, f"FFN gradient check failed. Max Rel Error: {max(errors):.2e}")
        self.assertLess(max(errors), 1e-5)

    def test_20_21_numerical_stability_large_inputs(self) -> None:
        """Large positive (+1000) and large negative (-1000) inputs produce no NaN or Inf."""
        ffn = FeedForwardNetwork(d_model=4, seed=42)
        X_large = np.array([
            [-1000.0, -100.0, -50.0, 0.0],
            [50.0, 100.0, 500.0, 1000.0],
        ])
        output = ffn.forward(X_large)
        self.assertFalse(np.isnan(output).any())
        self.assertFalse(np.isinf(output).any())

    def test_22_batch_independence(self) -> None:
        """Verifies no cross-batch element leakage during FFN forward pass."""
        ffn = FeedForwardNetwork(d_model=6, seed=42)
        x0 = np.random.randn(3, 6)
        x1 = np.random.randn(3, 6)
        X_batched = np.stack([x0, x1], axis=0)

        out_0 = ffn.forward(x0)
        out_1 = ffn.forward(x1)
        out_batched = ffn.forward(X_batched)

        np.testing.assert_allclose(out_batched[0], out_0, rtol=1e-6)
        np.testing.assert_allclose(out_batched[1], out_1, rtol=1e-6)

    def test_23_sequence_position_independence(self) -> None:
        """Verifies position-wise independent processing of tokens."""
        ffn = FeedForwardNetwork(d_model=4, seed=42)
        t0 = np.random.randn(1, 4)
        t1 = np.random.randn(1, 4)
        X_seq = np.vstack([t0, t1])

        out_t0 = ffn.forward(t0)
        out_seq = ffn.forward(X_seq)

        np.testing.assert_allclose(out_seq[0:1], out_t0, rtol=1e-6)

    def test_24_full_pipeline_integration(self) -> None:
        """
        Full integration test verifying:
        Text -> Tokenizer -> Embedding -> Positional Encoding -> Multi-Head Attention -> LayerNorm -> FeedForwardNetwork.
        """
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI feed forward neural network transformer!")

        text = "Hello NYSI"
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        emb = Embedding(num_embeddings=len(tokenizer.vocab), embedding_dim=16, seed=42)
        pe = SinusoidalPositionalEncoding(embedding_dim=16, max_len=100)
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4, seed=43, causal=True)
        ln = LayerNorm(normalized_shape=16)
        ffn = FeedForwardNetwork(d_model=16, d_ff=64, seed=44)

        model = Sequential([emb, pe, mha, ln, ffn])
        output = model.forward(token_ids)

        self.assertEqual(output.shape, (len(token_ids), 16))
        self.assertFalse(np.isnan(output).any())


if __name__ == "__main__":
    unittest.main()
