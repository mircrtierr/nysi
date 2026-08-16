"""
Unit tests for GradientAccumulator mathematical equivalence and micro-batch scaling.
"""

import unittest
import numpy as np
from nysi.nn.activations import Softmax
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.losses import CrossEntropyLoss
from nysi.training.accumulator import GradientAccumulator


class TestAccumulator(unittest.TestCase):

    def test_gradient_accumulation_mathematical_equivalence(self) -> None:
        """
        MATHEMATICAL EQUIVALENCE TEST:
        Verifies that accumulating K micro-batches of size B produces identical parameter
        gradients to a single batch of size K * B.
        """
        V = 20
        D = 16
        seq_len = 8

        # Create two identical models
        model_direct = TransformerLanguageModel(vocab_size=V, d_model=D, num_heads=2, num_layers=1, seed=42)
        model_accum = TransformerLanguageModel(vocab_size=V, d_model=D, num_heads=2, num_layers=1, seed=42)

        for p in model_direct.parameters():
            p.zero_grad()
        for p in model_accum.parameters():
            p.zero_grad()

        # Input data: 2 micro-batches of size 2 (Total batch size = 4)
        inputs_mb1 = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]], dtype=int)
        targets_mb1 = np.array([[2, 3, 4, 5, 6, 7, 8, 9], [3, 4, 5, 6, 7, 8, 9, 10]], dtype=int)

        inputs_mb2 = np.array([[3, 4, 5, 6, 7, 8, 9, 10], [4, 5, 6, 7, 8, 9, 10, 11]], dtype=int)
        targets_mb2 = np.array([[4, 5, 6, 7, 8, 9, 10, 11], [5, 6, 7, 8, 9, 10, 11, 12]], dtype=int)

        full_inputs = np.vstack([inputs_mb1, inputs_mb2])  # Shape: (4, 8)
        full_targets = np.vstack([targets_mb1, targets_mb2])  # Shape: (4, 8)

        loss_fn = CrossEntropyLoss()
        softmax = Softmax()

        # 1. Single Direct Large-Batch Pass (Batch Size = 4)
        logits_dir = model_direct.forward(full_inputs, use_cache=False)
        probs_dir = softmax.forward(logits_dir)
        loss_dir = loss_fn.forward(probs_dir, full_targets)

        grad_probs_dir = loss_fn.backward()
        grad_logits_dir = softmax.backward(grad_probs_dir)
        model_direct.backward(grad_logits_dir)

        # 2. Accumulation Pass (2 Micro-batches of Size 2)
        accumulator = GradientAccumulator(model_accum.parameters(), accumulation_steps=2)

        # Micro-batch 1
        logits_mb1 = model_accum.forward(inputs_mb1, use_cache=False)
        probs_mb1 = softmax.forward(logits_mb1)
        loss_mb1 = loss_fn.forward(probs_mb1, targets_mb1)
        grad_probs_mb1 = loss_fn.backward()
        grad_logits_mb1 = softmax.backward(grad_probs_mb1)
        model_accum.backward(grad_logits_mb1)
        accumulator.accumulate()

        # Micro-batch 2
        logits_mb2 = model_accum.forward(inputs_mb2, use_cache=False)
        probs_mb2 = softmax.forward(logits_mb2)
        loss_mb2 = loss_fn.forward(probs_mb2, targets_mb2)
        grad_probs_mb2 = loss_fn.backward()
        grad_logits_mb2 = softmax.backward(grad_probs_mb2)
        model_accum.backward(grad_logits_mb2)
        is_update = accumulator.accumulate()

        self.assertTrue(is_update)

        # Compare gradients across all parameters
        for p_dir, p_acc in zip(model_direct.parameters(), model_accum.parameters()):
            if p_dir.grad is not None and p_acc.grad is not None:
                np.testing.assert_allclose(p_acc.grad, p_dir.grad, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
