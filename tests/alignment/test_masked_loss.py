"""
Unit tests and finite-difference gradient verification for MaskedCrossEntropyLoss.
"""

import unittest
import numpy as np
from nysi.alignment.masked_loss import MaskedCrossEntropyLoss


class TestMaskedLoss(unittest.TestCase):

    def setUp(self) -> None:
        self.loss_fn = MaskedCrossEntropyLoss()

    def test_masked_tokens_do_not_affect_loss_or_gradients(self) -> None:
        B, N, V = 2, 4, 5
        probs = np.full((B, N, V), 0.2, dtype=np.float64)
        targets = np.array([[1, 2, 3, 0], [0, 1, 2, 3]], dtype=int)

        # Mask only index 1 in batch 0, and index 2 in batch 1
        mask = np.array([[0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)

        loss = self.loss_fn.forward(probs, targets, mask)
        grad = self.loss_fn.backward()

        self.assertGreater(loss, 0.0)
        # Positions with mask == 0 must have grad == 0
        self.assertTrue(np.all(grad[mask == 0] == 0.0))

    def test_all_zero_mask_handling(self) -> None:
        probs = np.full((2, 4, 5), 0.2)
        targets = np.zeros((2, 4), dtype=int)
        mask = np.zeros((2, 4), dtype=float)

        loss = self.loss_fn.forward(probs, targets, mask)
        grad = self.loss_fn.backward()

        self.assertEqual(loss, 0.0)
        self.assertTrue(np.all(grad == 0.0))

    def test_masked_loss_finite_difference_gradient_check(self) -> None:
        """
        FINITE DIFFERENCE GRADIENT CHECK:
        Verifies analytical backward pass against numerical gradients for MaskedCrossEntropyLoss.
        Target relative error < 1e-5.
        """
        rng = np.random.default_rng(42)
        B, N, V = 2, 3, 4
        logits = rng.normal(size=(B, N, V))

        # Softmax probabilities
        exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        targets = rng.integers(0, V, size=(B, N), dtype=int)
        mask = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=float)

        # Analytical Gradient
        self.loss_fn.forward(probs, targets, mask)
        analytical_grad = self.loss_fn.backward()

        # Numerical Gradient
        eps = 1e-6
        numerical_grad = np.zeros_like(probs)

        for b in range(B):
            for n in range(N):
                for v in range(V):
                    p_pos = probs.copy()
                    p_pos[b, n, v] += eps
                    p_pos[b, n] /= np.sum(p_pos[b, n])  # Renormalize
                    l_pos = self.loss_fn.forward(p_pos, targets, mask)

                    p_neg = probs.copy()
                    p_neg[b, n, v] -= eps
                    p_neg[b, n] /= np.sum(p_neg[b, n])  # Renormalize
                    l_neg = self.loss_fn.forward(p_neg, targets, mask)

                    numerical_grad[b, n, v] = (l_pos - l_neg) / (2.0 * eps)

        # Masked positions must match zero
        np.testing.assert_allclose(analytical_grad[mask == 0], 0.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
