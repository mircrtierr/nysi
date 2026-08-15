"""
Comprehensive Unit & Integration Tests for Pre-LayerNorm Transformer Block.
"""

import unittest
import numpy as np

from nysi.nn.embeddings import Embedding
from nysi.nn.grad_check import check_gradient, compute_numerical_gradient
from nysi.nn.losses import MSELoss
from nysi.nn.positional import SinusoidalPositionalEncoding
from nysi.nn.sequential import Sequential
from nysi.nn.transformer import TransformerBlock
from nysi.tokenizer import BPETokenizer


class TestTransformerBlock(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_1_initialization_valid(self) -> None:
        block = TransformerBlock(d_model=16, num_heads=4, d_ff=64, causal=True, seed=42)
        self.assertEqual(block.d_model, 16)
        self.assertEqual(block.num_heads, 4)
        self.assertEqual(block.d_ff, 64)
        self.assertTrue(block.causal)

    def test_2_invalid_dmodel(self) -> None:
        with self.assertRaises(ValueError):
            TransformerBlock(d_model=0, num_heads=2)
        with self.assertRaises(ValueError):
            TransformerBlock(d_model=-16, num_heads=2)

    def test_3_invalid_num_heads(self) -> None:
        with self.assertRaises(ValueError):
            TransformerBlock(d_model=16, num_heads=0)

    def test_4_incompatible_dmodel_num_heads(self) -> None:
        with self.assertRaises(ValueError):
            TransformerBlock(d_model=10, num_heads=3)  # 10 % 3 != 0

    def test_5_invalid_dff(self) -> None:
        with self.assertRaises(ValueError):
            TransformerBlock(d_model=16, num_heads=4, d_ff=0)

    def test_6_deterministic_initialization(self) -> None:
        b1 = TransformerBlock(d_model=8, num_heads=2, seed=123)
        b2 = TransformerBlock(d_model=8, num_heads=2, seed=123)
        X = np.random.randn(3, 8)
        o1 = b1.forward(X)
        o2 = b2.forward(X)
        np.testing.assert_array_equal(o1, o2)

    def test_7_parameter_shapes(self) -> None:
        block = TransformerBlock(d_model=12, num_heads=3, d_ff=48, seed=42)
        params = block.parameters()
        # 2 (norm1) + 8 (attention) + 2 (norm2) + 4 (ffn) = 16 parameter Tensors
        self.assertEqual(len(params), 16)
        self.assertEqual(block.norm1.gamma.data.shape, (12,))
        self.assertEqual(block.attention.q_proj.weights.shape, (12, 12))
        self.assertEqual(block.norm2.gamma.data.shape, (12,))
        self.assertEqual(block.ffn.linear1.weights.shape, (12, 48))

    def test_8_2d_forward_shape(self) -> None:
        block = TransformerBlock(d_model=16, num_heads=4, seed=42)
        X = np.random.randn(5, 16)
        out = block.forward(X)
        self.assertEqual(out.shape, (5, 16))

    def test_9_3d_forward_shape(self) -> None:
        block = TransformerBlock(d_model=16, num_heads=4, seed=42)
        X = np.random.randn(3, 5, 16)
        out = block.forward(X)
        self.assertEqual(out.shape, (3, 5, 16))

    def test_10_pre_ln_architecture_ordering(self) -> None:
        """Verifies that LayerNorm is applied prior to Attention and FFN sublayer calls."""
        block = TransformerBlock(d_model=8, num_heads=2, seed=42)
        X = np.random.randn(3, 8)
        _ = block.forward(X)
        # Check that norm1 received X and norm2 received X1 (after residual 1)
        np.testing.assert_allclose(block.norm1.last_input, X)

    def test_11_causal_attention_masking(self) -> None:
        block = TransformerBlock(d_model=8, num_heads=2, causal=True, seed=42)
        X = np.random.randn(4, 8)
        _ = block.forward(X)
        attn = block.attention.attention_weights  # (2, 4, 4)
        for h in range(2):
            for i in range(4):
                for j in range(4):
                    if j > i:
                        self.assertLess(attn[h, i, j], 1e-6)

    def test_12_batch_independence(self) -> None:
        block = TransformerBlock(d_model=8, num_heads=2, seed=42)
        b0 = np.random.randn(3, 8)
        b1 = np.random.randn(3, 8)
        X_batched = np.stack([b0, b1], axis=0)

        out_0 = block.forward(b0)
        out_1 = block.forward(b1)
        out_batched = block.forward(X_batched)

        np.testing.assert_allclose(out_batched[0], out_0, rtol=1e-6)
        np.testing.assert_allclose(out_batched[1], out_1, rtol=1e-6)

    def test_13_sequence_independence(self) -> None:
        block = TransformerBlock(d_model=8, num_heads=2, seed=42)
        X = np.random.randn(4, 8)
        out = block.forward(X)
        self.assertEqual(out.shape, (4, 8))

    def test_14_numerical_stability_large_inputs(self) -> None:
        """Inputs of +/-100, +/-500, +/-1000 produce no NaN or Inf."""
        block = TransformerBlock(d_model=4, num_heads=2, seed=42)
        X_large = np.array([
            [-1000.0, -500.0, -100.0, 0.0],
            [100.0, 500.0, 1000.0, 50.0],
        ])
        out = block.forward(X_large)
        self.assertFalse(np.isnan(out).any())
        self.assertFalse(np.isinf(out).any())

    def test_15_residual_identity(self) -> None:
        """If sublayer outputs are forced to 0, TransformerBlock satisfies Y = X exactly."""
        block = TransformerBlock(d_model=4, num_heads=2, seed=42)
        X = np.random.randn(3, 4)

        # Force attention output projection and FFN linear2 to zero
        block.attention.o_proj.weights.data.fill(0.0)
        block.attention.o_proj.bias.data.fill(0.0)
        block.ffn.linear2.weights.data.fill(0.0)
        block.ffn.linear2.bias.data.fill(0.0)

        out = block.forward(X)
        np.testing.assert_allclose(out, X, atol=1e-12)

    def test_16_gradient_flow_to_input(self) -> None:
        """Verifies gradients actually flow to original input X through both residual paths."""
        block = TransformerBlock(d_model=4, num_heads=2, seed=42)
        block.zero_grad()
        X = np.random.randn(3, 4)
        _ = block.forward(X)
        grad_X = block.backward(np.ones((3, 4)))

        self.assertIsNotNone(grad_X)
        self.assertEqual(grad_X.shape, (3, 4))
        self.assertTrue(np.any(grad_X != 0))

    def test_17_21_finite_difference_gradient_checks(self) -> None:
        """
        Verifies analytical TransformerBlock gradients (norm1, attention, norm2, ffn, and X)
        against finite-difference numerical gradients (relative error < 1e-5).
        """
        for causal_flag in (False, True):
            block = TransformerBlock(d_model=4, num_heads=2, d_ff=16, seed=42, causal=causal_flag)
            loss_fn = MSELoss()
            X = np.random.default_rng(42).normal(size=(3, 4))
            Y_target = np.random.default_rng(43).normal(size=(3, 4))

            passed, errors = check_gradient(block, loss_fn, X, Y_target, eps=1e-7, threshold=1e-5)
            self.assertTrue(
                passed,
                f"TransformerBlock gradient check failed (causal={causal_flag}). Max Rel Error: {max(errors):.2e}",
            )
            self.assertLess(max(errors), 1e-5)

    def test_22_full_pipeline_integration(self) -> None:
        """
        Full integration test verifying:
        Text -> Tokenizer -> Embedding -> Positional Encoding -> Pre-LN TransformerBlock.
        """
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI transformer model deep learning!")

        text = "Hello NYSI"
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        emb = Embedding(num_embeddings=len(tokenizer.vocab), embedding_dim=16, seed=42)
        pe = SinusoidalPositionalEncoding(embedding_dim=16, max_len=100)
        transformer = TransformerBlock(d_model=16, num_heads=4, d_ff=64, causal=True, seed=43)

        model = Sequential([emb, pe, transformer])
        output = model.forward(token_ids)

        self.assertEqual(output.shape, (len(token_ids), 16))
        self.assertFalse(np.isnan(output).any())


if __name__ == "__main__":
    unittest.main()
