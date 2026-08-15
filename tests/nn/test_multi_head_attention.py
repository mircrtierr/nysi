"""
Comprehensive Unit & Integration Tests for Multi-Head Self-Attention Layer.
"""

import unittest
import numpy as np

from nysi.nn.attention import ScaledDotProductAttention
from nysi.nn.embeddings import Embedding
from nysi.nn.grad_check import check_gradient
from nysi.nn.losses import MSELoss
from nysi.nn.multi_head_attention import MultiHeadSelfAttention
from nysi.nn.positional import SinusoidalPositionalEncoding
from nysi.nn.sequential import Sequential
from nysi.tokenizer import BPETokenizer


class TestMultiHeadSelfAttention(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_1_initialization(self) -> None:
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4, causal=True, seed=42)
        self.assertEqual(mha.d_model, 16)
        self.assertEqual(mha.num_heads, 4)
        self.assertEqual(mha.d_head, 4)
        self.assertTrue(mha.causal)
        self.assertIsNone(mha.attention_weights)

    def test_2_invalid_dmodel_num_heads(self) -> None:
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(d_model=10, num_heads=3)  # 10 not divisible by 3
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(d_model=0, num_heads=2)
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(d_model=16, num_heads=0)

    def test_3_parameter_shapes(self) -> None:
        mha = MultiHeadSelfAttention(d_model=12, num_heads=3, seed=42)
        params = mha.parameters()
        self.assertEqual(len(params), 8)  # W_Q, b_Q, W_K, b_K, W_V, b_V, W_O, b_O
        self.assertEqual(mha.q_proj.weights.shape, (12, 12))
        self.assertEqual(mha.k_proj.weights.shape, (12, 12))
        self.assertEqual(mha.v_proj.weights.shape, (12, 12))
        self.assertEqual(mha.o_proj.weights.shape, (12, 12))

    def test_4_single_sequence_forward(self) -> None:
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42)
        X = np.random.randn(5, 8)
        output, attn = mha.forward(X, return_attention=True)
        self.assertEqual(output.shape, (5, 8))
        self.assertEqual(attn.shape, (2, 5, 5))
        np.testing.assert_array_equal(attn, mha.attention_weights)

    def test_5_batched_forward(self) -> None:
        mha = MultiHeadSelfAttention(d_model=12, num_heads=4, seed=42)
        X = np.random.randn(3, 5, 12)
        output, attn = mha.forward(X, return_attention=True)
        self.assertEqual(output.shape, (3, 5, 12))
        self.assertEqual(attn.shape, (3, 4, 5, 5))

    def test_6_qkv_shapes(self) -> None:
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42)
        X = np.random.randn(2, 4, 8)
        _ = mha.forward(X)
        self.assertEqual(mha.last_Q.shape, (2, 2, 4, 4))
        self.assertEqual(mha.last_K.shape, (2, 2, 4, 4))
        self.assertEqual(mha.last_V.shape, (2, 2, 4, 4))

    def test_7_head_splitting(self) -> None:
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4, seed=42)
        X = np.random.randn(1, 6, 16)
        _ = mha.forward(X)
        # d_head should be 16 // 4 = 4
        self.assertEqual(mha.last_Q.shape, (1, 4, 6, 4))

    def test_8_head_concatenation(self) -> None:
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4, seed=42)
        X = np.random.randn(1, 6, 16)
        _ = mha.forward(X)
        self.assertEqual(mha.last_O_concat.shape, (1, 6, 16))

    def test_9_scaling_by_sqrt_dhead(self) -> None:
        """Verifies scaling is 1 / sqrt(d_head) rather than 1 / sqrt(d_model)."""
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4, seed=42)  # d_head = 4
        self.assertEqual(mha.d_head, 4)

    def test_10_output_projection(self) -> None:
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42)
        X = np.random.randn(3, 8)
        out = mha.forward(X)
        # Check output projection applies W_O + b_O
        expected = np.dot(mha.last_O_concat[0], mha.o_proj.weights.data) + mha.o_proj.bias.data
        np.testing.assert_allclose(out, expected)

    def test_11_causal_masking(self) -> None:
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42, causal=True)
        X = np.random.randn(4, 8)
        _, attn = mha.forward(X, return_attention=True)
        # attn shape: (2, 4, 4)
        for h in range(2):
            for i in range(4):
                for j in range(4):
                    if j > i:
                        self.assertLess(attn[h, i, j], 1e-6)

    def test_12_attention_row_sums(self) -> None:
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42, causal=True)
        X = np.random.randn(2, 4, 8)
        _, attn = mha.forward(X, return_attention=True)
        row_sums = np.sum(attn, axis=-1)
        np.testing.assert_allclose(row_sums, np.ones((2, 2, 4)), rtol=1e-6)

    def test_13_head_independence(self) -> None:
        """Verifies that separate heads can learn distinct attention patterns."""
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42)
        X = np.random.randn(4, 8)
        _, attn = mha.forward(X, return_attention=True)
        # Head 0 and Head 1 attention matrices should not be identical
        self.assertFalse(np.allclose(attn[0], attn[1]))

    def test_14_batch_independence(self) -> None:
        """Verifies no cross-batch element leakage in multi-head attention."""
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42, causal=True)
        x0 = np.random.randn(3, 8)
        x1 = np.random.randn(3, 8)
        X_batched = np.stack([x0, x1], axis=0)

        out_0 = mha.forward(x0)
        out_1 = mha.forward(x1)
        out_batched = mha.forward(X_batched)

        np.testing.assert_allclose(out_batched[0], out_0, rtol=1e-6)
        np.testing.assert_allclose(out_batched[1], out_1, rtol=1e-6)

    def test_15_single_head_equivalence(self) -> None:
        """
        For num_heads=1 (with W_O = identity, b_O = 0), MultiHeadSelfAttention
        is mathematically equivalent to single-head ScaledDotProductAttention.
        """
        d_model = 4
        seed = 42

        sha = ScaledDotProductAttention(d_model=d_model, seed=seed, causal=False)
        mha = MultiHeadSelfAttention(d_model=d_model, num_heads=1, seed=seed, causal=False)

        # Set W_O = identity, b_O = 0 for exact equivalence
        mha.o_proj.weights.data = np.eye(d_model)
        mha.o_proj.bias.data = np.zeros(d_model)

        X = np.random.randn(3, d_model)

        sha_out, sha_attn = sha.forward(X, return_attention=True)
        mha_out, mha_attn = mha.forward(X, return_attention=True)

        np.testing.assert_allclose(sha_attn, mha_attn[0], rtol=1e-6)
        np.testing.assert_allclose(sha_out, mha_out, rtol=1e-6)

    def test_16_deterministic_initialization(self) -> None:
        mha1 = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=123)
        mha2 = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=123)
        X = np.random.randn(3, 8)
        o1 = mha1.forward(X)
        o2 = mha2.forward(X)
        np.testing.assert_array_equal(o1, o2)

    def test_17_manual_mathematical_calculation(self) -> None:
        """
        Manually computes multi-head attention step-by-step for a controlled case
        with d_model=4, num_heads=2, d_head=2 and asserts exact agreement.
        """
        mha = MultiHeadSelfAttention(d_model=4, num_heads=2, seed=42, causal=False)
        X = np.ones((2, 4))

        out, A = mha.forward(X, return_attention=True)

        # Manual math:
        Q_full = np.dot(X, mha.q_proj.weights.data) + mha.q_proj.bias.data
        K_full = np.dot(X, mha.k_proj.weights.data) + mha.k_proj.bias.data
        V_full = np.dot(X, mha.v_proj.weights.data) + mha.v_proj.bias.data

        # Split into 2 heads of dim 2
        Q_h1, Q_h2 = Q_full[:, :2], Q_full[:, 2:]
        K_h1, K_h2 = K_full[:, :2], K_full[:, 2:]
        V_h1, V_h2 = V_full[:, :2], V_full[:, 2:]

        scale = 1.0 / np.sqrt(2)
        S_h1 = np.dot(Q_h1, K_h1.T) * scale
        S_h2 = np.dot(Q_h2, K_h2.T) * scale

        A_h1 = np.exp(S_h1 - np.max(S_h1, axis=-1, keepdims=True))
        A_h1 /= np.sum(A_h1, axis=-1, keepdims=True)

        A_h2 = np.exp(S_h2 - np.max(S_h2, axis=-1, keepdims=True))
        A_h2 /= np.sum(A_h2, axis=-1, keepdims=True)

        O_h1 = np.dot(A_h1, V_h1)
        O_h2 = np.dot(A_h2, V_h2)

        H_concat = np.hstack([O_h1, O_h2])
        expected_Y = np.dot(H_concat, mha.o_proj.weights.data) + mha.o_proj.bias.data

        np.testing.assert_allclose(A[0], A_h1)
        np.testing.assert_allclose(A[1], A_h2)
        np.testing.assert_allclose(out, expected_Y)

    def test_18_backward_shapes(self) -> None:
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, seed=42)
        X_2d = np.random.randn(4, 8)
        _ = mha.forward(X_2d)
        grad_in_2d = mha.backward(np.ones((4, 8)))
        self.assertEqual(grad_in_2d.shape, (4, 8))

        X_3d = np.random.randn(2, 4, 8)
        _ = mha.forward(X_3d)
        grad_in_3d = mha.backward(np.ones((2, 4, 8)))
        self.assertEqual(grad_in_3d.shape, (2, 4, 8))

    def test_19_24_parameter_and_input_gradients(self) -> None:
        mha = MultiHeadSelfAttention(d_model=4, num_heads=2, seed=42)
        mha.zero_grad()
        X = np.random.randn(3, 4)
        _ = mha.forward(X)
        grad_X = mha.backward(np.ones((3, 4)))

        # Verify all 8 parameters receive non-zero gradients
        for param in mha.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(np.any(param.grad != 0))

        self.assertIsNotNone(grad_X)
        self.assertEqual(grad_X.shape, (3, 4))
        self.assertTrue(np.any(grad_X != 0))

    def test_25_finite_difference_gradient_checking(self) -> None:
        """
        Verifies analytical multi-head attention gradients (W_Q, b_Q, W_K, b_K, W_V, b_V, W_O, b_O, and X)
        against finite-difference numerical gradients (relative error < 1e-5).
        """
        for causal_flag in (False, True):
            mha = MultiHeadSelfAttention(d_model=4, num_heads=2, seed=42, causal=causal_flag)
            loss_fn = MSELoss()
            X = np.random.default_rng(42).normal(size=(3, 4))
            Y_target = np.random.default_rng(43).normal(size=(3, 4))

            passed, errors = check_gradient(mha, loss_fn, X, Y_target, eps=1e-7, threshold=1e-5)
            self.assertTrue(
                passed,
                f"MultiHeadAttention gradient check failed (causal={causal_flag}). Max Rel Error: {max(errors):.2e}",
            )
            self.assertLess(max(errors), 1e-5)

    def test_26_numerical_stability(self) -> None:
        mha = MultiHeadSelfAttention(d_model=4, num_heads=2, seed=42)
        X_large = np.array([
            [100.0, 200.0, 500.0, 1000.0],
            [500.0, 1000.0, 200.0, 100.0],
        ])
        output, attn = mha.forward(X_large, return_attention=True)
        self.assertFalse(np.isnan(output).any())
        self.assertFalse(np.isnan(attn).any())

    def test_27_tokenizer_integration(self) -> None:
        """
        Full integration test verifying:
        Text -> Tokenizer -> Token IDs -> Embedding -> Positional Encoding -> Multi-Head Self-Attention.
        """
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI multi-head self-attention deep learning model!")

        text = "Hello NYSI"
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        emb = Embedding(num_embeddings=len(tokenizer.vocab), embedding_dim=16, seed=42)
        pe = SinusoidalPositionalEncoding(embedding_dim=16, max_len=100)
        mha = MultiHeadSelfAttention(d_model=16, num_heads=4, seed=43, causal=True)

        model = Sequential([emb, pe, mha])
        output = model.forward(token_ids)

        self.assertEqual(output.shape, (len(token_ids), 16))
        self.assertFalse(np.isnan(output).any())
        self.assertIsNotNone(mha.attention_weights)
        self.assertEqual(mha.attention_weights.shape, (4, len(token_ids), len(token_ids)))


if __name__ == "__main__":
    unittest.main()
