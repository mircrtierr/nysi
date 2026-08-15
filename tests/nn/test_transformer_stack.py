"""
Comprehensive Unit & Integration Tests for Transformer Stack.
"""

import unittest
import numpy as np

from nysi.nn.grad_check import check_gradient
from nysi.nn.losses import MSELoss
from nysi.nn.transformer_stack import TransformerStack


class TestTransformerStack(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_initialization_and_attributes(self) -> None:
        stack = TransformerStack(d_model=16, num_heads=4, num_layers=3, d_ff=64, causal=True, seed=42)
        self.assertEqual(stack.d_model, 16)
        self.assertEqual(stack.num_heads, 4)
        self.assertEqual(stack.num_layers, 3)
        self.assertEqual(stack.d_ff, 64)
        self.assertTrue(stack.causal)
        self.assertEqual(len(stack.blocks), 3)

    def test_invalid_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            TransformerStack(d_model=16, num_heads=4, num_layers=0)
        with self.assertRaises(ValueError):
            TransformerStack(d_model=10, num_heads=3, num_layers=2)

    def test_parameter_count_and_shapes(self) -> None:
        stack = TransformerStack(d_model=16, num_heads=4, num_layers=2, d_ff=64, seed=42)
        params = stack.parameters()
        # 2 blocks * 16 params + 2 final norm params = 34 parameter Tensors
        self.assertEqual(len(params), 34)

    def test_2d_and_3d_forward(self) -> None:
        stack = TransformerStack(d_model=8, num_heads=2, num_layers=2, seed=42)
        X_2d = np.random.randn(4, 8)
        out_2d = stack.forward(X_2d)
        self.assertEqual(out_2d.shape, (4, 8))

        X_3d = np.random.randn(2, 4, 8)
        out_3d = stack.forward(X_3d)
        self.assertEqual(out_3d.shape, (2, 4, 8))

    def test_causal_propagation_all_blocks(self) -> None:
        stack = TransformerStack(d_model=8, num_heads=2, num_layers=2, causal=True, seed=42)
        X = np.random.randn(4, 8)
        _ = stack.forward(X)
        for block in stack.blocks:
            attn = block.attention.attention_weights
            for h in range(2):
                for i in range(4):
                    for j in range(4):
                        if j > i:
                            self.assertLess(attn[h, i, j], 1e-6)

    def test_batch_independence(self) -> None:
        stack = TransformerStack(d_model=8, num_heads=2, num_layers=2, seed=42)
        b0 = np.random.randn(3, 8)
        b1 = np.random.randn(3, 8)
        X_batched = np.stack([b0, b1], axis=0)

        out_0 = stack.forward(b0)
        out_1 = stack.forward(b1)
        out_batched = stack.forward(X_batched)

        np.testing.assert_allclose(out_batched[0], out_0, rtol=1e-6)
        np.testing.assert_allclose(out_batched[1], out_1, rtol=1e-6)

    def test_numerical_stability(self) -> None:
        stack = TransformerStack(d_model=4, num_heads=2, num_layers=2, seed=42)
        X_large = np.array([
            [-1000.0, -500.0, 100.0, 500.0],
            [50.0, 1000.0, -100.0, 0.0],
        ])
        out = stack.forward(X_large)
        self.assertFalse(np.isnan(out).any())
        self.assertFalse(np.isinf(out).any())

    def test_backward_and_finite_difference_check(self) -> None:
        stack = TransformerStack(d_model=4, num_heads=2, num_layers=2, d_ff=16, seed=42)
        loss_fn = MSELoss()
        X = np.random.default_rng(42).normal(size=(3, 4))
        Y_target = np.random.default_rng(43).normal(size=(3, 4))

        passed, errors = check_gradient(stack, loss_fn, X, Y_target, eps=1e-7, threshold=1e-5)
        self.assertTrue(passed, f"TransformerStack gradient check failed. Max Rel Error: {max(errors):.2e}")
        self.assertLess(max(errors), 1e-5)


if __name__ == "__main__":
    unittest.main()
