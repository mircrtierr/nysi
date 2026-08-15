"""
Comprehensive Unit & Integration Tests for Scaled Dot-Product Self-Attention Layer.
"""

import unittest
import numpy as np

from nysi.nn.attention import ScaledDotProductAttention
from nysi.nn.embeddings import Embedding
from nysi.nn.grad_check import check_gradient
from nysi.nn.losses import MSELoss
from nysi.nn.positional import SinusoidalPositionalEncoding
from nysi.nn.sequential import Sequential
from nysi.tokenizer import BPETokenizer


class TestScaledDotProductAttention(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_initialization_and_attributes(self) -> None:
        attn = ScaledDotProductAttention(d_model=16, d_k=8, seed=42, causal=True)
        self.assertEqual(attn.d_model, 16)
        self.assertEqual(attn.d_k, 8)
        self.assertTrue(attn.causal)
        self.assertIsNone(attn.attention_weights)

    def test_parameter_shapes(self) -> None:
        attn = ScaledDotProductAttention(d_model=12, d_k=8, seed=42)
        params = attn.parameters()
        self.assertEqual(len(params), 6)  # W_Q, b_Q, W_K, b_K, W_V, b_V
        self.assertEqual(attn.q_proj.weights.shape, (12, 8))
        self.assertEqual(attn.q_proj.bias.shape, (8,))
        self.assertEqual(attn.k_proj.weights.shape, (12, 8))
        self.assertEqual(attn.k_proj.bias.shape, (8,))
        self.assertEqual(attn.v_proj.weights.shape, (12, 8))
        self.assertEqual(attn.v_proj.bias.shape, (8,))

    def test_single_sequence_forward_2d(self) -> None:
        attn = ScaledDotProductAttention(d_model=8, seed=42)
        X = np.random.randn(5, 8)
        output, weights = attn.forward(X, return_attention=True)
        self.assertEqual(output.shape, (5, 8))
        self.assertEqual(weights.shape, (5, 5))
        np.testing.assert_array_equal(weights, attn.attention_weights)

    def test_batched_forward_3d(self) -> None:
        attn = ScaledDotProductAttention(d_model=8, seed=42)
        X = np.random.randn(3, 5, 8)
        output, weights = attn.forward(X, return_attention=True)
        self.assertEqual(output.shape, (3, 5, 8))
        self.assertEqual(weights.shape, (3, 5, 5))

    def test_qkv_projection_shapes(self) -> None:
        attn = ScaledDotProductAttention(d_model=16, d_k=8, seed=42)
        X = np.random.randn(2, 4, 16)
        _ = attn.forward(X)
        self.assertEqual(attn.last_Q.shape, (2, 4, 8))
        self.assertEqual(attn.last_K.shape, (2, 4, 8))
        self.assertEqual(attn.last_V.shape, (2, 4, 8))

    def test_scaled_dot_product_equation_manual_verification(self) -> None:
        """
        Manually calculates QK^T / sqrt(d_k) -> Softmax -> AV for a deterministic example
        and asserts that ScaledDotProductAttention matches the exact manual math.
        """
        attn = ScaledDotProductAttention(d_model=4, d_k=4, seed=42, causal=False)
        X = np.ones((3, 4))

        output, A = attn.forward(X, return_attention=True)

        # Manual calculation:
        Q = np.dot(X, attn.q_proj.weights.data) + attn.q_proj.bias.data
        K = np.dot(X, attn.k_proj.weights.data) + attn.k_proj.bias.data
        V = np.dot(X, attn.v_proj.weights.data) + attn.v_proj.bias.data

        scale = 1.0 / np.sqrt(4)
        scores = np.dot(Q, K.T) * scale
        max_s = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        expected_A = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        expected_O = np.dot(expected_A, V)

        np.testing.assert_allclose(A, expected_A)
        np.testing.assert_allclose(output, expected_O)

    def test_softmax_numerical_stability(self) -> None:
        """Verifies that large pre-softmax scores (100, 200, 500) do not produce NaN or Inf."""
        attn = ScaledDotProductAttention(d_model=4, seed=42)
        X_large = np.array([
            [100.0, 200.0, 500.0, 1000.0],
            [500.0, 1000.0, 200.0, 100.0],
        ])
        output, weights = attn.forward(X_large, return_attention=True)
        self.assertFalse(np.isnan(output).any())
        self.assertFalse(np.isnan(weights).any())
        self.assertFalse(np.isinf(output).any())
        self.assertFalse(np.isinf(weights).any())

    def test_causal_mask_behavior(self) -> None:
        """
        Verifies that when causal=True, token position i cannot attend to future positions j > i.
        Attention weights A[i, j] should be approximately 0 for j > i.
        """
        attn = ScaledDotProductAttention(d_model=8, seed=42, causal=True)
        X = np.random.randn(4, 8)
        _, weights = attn.forward(X, return_attention=True)

        for i in range(4):
            for j in range(4):
                if j > i:
                    self.assertLess(weights[i, j], 1e-6, f"Future position {j} attended by position {i}")
                else:
                    self.assertGreater(weights[i, j], 0.0)

    def test_non_causal_behavior(self) -> None:
        """Verifies that when causal=False, tokens can attend to future positions."""
        attn = ScaledDotProductAttention(d_model=8, seed=42, causal=False)
        X = np.random.randn(4, 8)
        _, weights = attn.forward(X, return_attention=True)

        self.assertTrue(np.all(weights[0, 1:] > 1e-4))

    def test_attention_row_sums(self) -> None:
        """Verifies that every row of the attention matrix sums to 1.0."""
        for causal_flag in (False, True):
            attn = ScaledDotProductAttention(d_model=8, seed=42, causal=causal_flag)
            X = np.random.randn(2, 5, 8)
            _, weights = attn.forward(X, return_attention=True)
            row_sums = np.sum(weights, axis=-1)
            np.testing.assert_allclose(row_sums, np.ones((2, 5)), rtol=1e-6)

    def test_output_and_backward_shapes(self) -> None:
        attn = ScaledDotProductAttention(d_model=12, d_k=8, seed=42)
        X_2d = np.random.randn(4, 12)
        out_2d = attn.forward(X_2d)
        grad_in_2d = attn.backward(np.ones((4, 8)))
        self.assertEqual(out_2d.shape, (4, 8))
        self.assertEqual(grad_in_2d.shape, (4, 12))

        X_3d = np.random.randn(2, 4, 12)
        out_3d = attn.forward(X_3d)
        grad_in_3d = attn.backward(np.ones((2, 4, 8)))
        self.assertEqual(out_3d.shape, (2, 4, 8))
        self.assertEqual(grad_in_3d.shape, (2, 4, 12))

    def test_parameter_gradients_calculated(self) -> None:
        attn = ScaledDotProductAttention(d_model=4, d_k=4, seed=42)
        attn.zero_grad()
        X = np.random.randn(3, 4)
        _ = attn.forward(X)
        _ = attn.backward(np.ones((3, 4)))

        self.assertIsNotNone(attn.q_proj.weights.grad)
        self.assertIsNotNone(attn.k_proj.weights.grad)
        self.assertIsNotNone(attn.v_proj.weights.grad)
        self.assertTrue(np.any(attn.q_proj.weights.grad != 0))
        self.assertTrue(np.any(attn.k_proj.weights.grad != 0))
        self.assertTrue(np.any(attn.v_proj.weights.grad != 0))

    def test_numerical_finite_difference_gradient_checking(self) -> None:
        """
        Verifies analytical attention gradients (W_Q, b_Q, W_K, b_K, W_V, b_V, and X)
        against finite-difference numerical gradients (relative error < 1e-5).
        """
        for causal_flag in (False, True):
            attn = ScaledDotProductAttention(d_model=4, d_k=4, seed=42, causal=causal_flag)
            loss_fn = MSELoss()
            X = np.random.default_rng(42).normal(size=(3, 4))
            Y_target = np.random.default_rng(43).normal(size=(3, 4))

            passed, errors = check_gradient(attn, loss_fn, X, Y_target, eps=1e-7, threshold=1e-5)
            self.assertTrue(
                passed,
                f"Attention gradient check failed (causal={causal_flag}). Max Rel Error: {max(errors):.2e}",
            )
            self.assertLess(max(errors), 1e-5)

    def test_deterministic_initialization(self) -> None:
        a1 = ScaledDotProductAttention(d_model=8, seed=123)
        a2 = ScaledDotProductAttention(d_model=8, seed=123)
        X = np.random.randn(3, 8)
        o1 = a1.forward(X)
        o2 = a2.forward(X)
        np.testing.assert_array_equal(o1, o2)

    def test_batch_independence(self) -> None:
        """Verifies no cross-batch element leakage during Q, K, V attention operations."""
        attn = ScaledDotProductAttention(d_model=6, seed=42, causal=True)
        x0 = np.random.randn(3, 6)
        x1 = np.random.randn(3, 6)
        X_batched = np.stack([x0, x1], axis=0)

        out_0_single = attn.forward(x0)
        out_1_single = attn.forward(x1)
        out_batched = attn.forward(X_batched)

        np.testing.assert_allclose(out_batched[0], out_0_single, rtol=1e-6)
        np.testing.assert_allclose(out_batched[1], out_1_single, rtol=1e-6)

    def test_tokenizer_embedding_positional_attention_integration(self) -> None:
        """
        Full integration test verifying:
        Text -> Tokenizer -> Token IDs -> Embedding -> Positional Encoding -> Self-Attention.
        """
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI self-attention deep learning model!")

        text = "Hello NYSI"
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        emb = Embedding(num_embeddings=len(tokenizer.vocab), embedding_dim=16, seed=42)
        pe = SinusoidalPositionalEncoding(embedding_dim=16, max_len=100)
        attn = ScaledDotProductAttention(d_model=16, seed=43, causal=True)

        model = Sequential([emb, pe, attn])
        output = model.forward(token_ids)

        self.assertEqual(output.shape, (len(token_ids), 16))
        self.assertFalse(np.isnan(output).any())
        self.assertIsNotNone(attn.attention_weights)
        self.assertEqual(attn.attention_weights.shape, (len(token_ids), len(token_ids)))


if __name__ == "__main__":
    unittest.main()
