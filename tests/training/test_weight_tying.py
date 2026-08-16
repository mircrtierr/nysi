"""
Unit tests for Weight Tying and finite-difference gradient checking.
"""

import unittest
import numpy as np
from nysi.nn.activations import Softmax
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.losses import CrossEntropyLoss


class TestWeightTying(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_weight_tying_parameter_count(self) -> None:
        model_untied = TransformerLanguageModel(
            vocab_size=50,
            d_model=16,
            num_heads=2,
            num_layers=1,
            tie_embeddings=False,
            seed=42,
        )

        model_tied = TransformerLanguageModel(
            vocab_size=50,
            d_model=16,
            num_heads=2,
            num_layers=1,
            tie_embeddings=True,
            seed=42,
        )

        diff = model_untied.parameter_count() - model_tied.parameter_count()
        # Parameter difference must equal vocab_size * d_model (50 * 16 = 800)
        self.assertEqual(diff, 50 * 16)

    def test_weight_tying_finite_difference_gradient_check(self) -> None:
        """
        FINITE-DIFFERENCE GRADIENT CHECKING FOR WEIGHT TYING:
        Verifies analytical weight-tied gradients match central finite differences (E < 1e-5).
        """
        V = 10
        D = 8
        model = TransformerLanguageModel(
            vocab_size=V,
            d_model=D,
            num_heads=2,
            num_layers=1,
            d_ff=16,
            tie_embeddings=True,
            seed=42,
        )
        loss_fn = CrossEntropyLoss()
        softmax = Softmax()
        tokens = np.array([[1, 3, 5]], dtype=int)
        targets = np.array([[3, 5, 2]], dtype=int)

        # Zero parameter gradients
        for p in model.parameters():
            p.zero_grad()

        # Forward pass & analytical backward pass
        logits = model.forward(tokens, use_cache=False)
        probs = softmax.forward(logits)
        loss = loss_fn.forward(probs, targets)

        grad_probs = loss_fn.backward()
        grad_logits = softmax.backward(grad_probs)
        model.backward(grad_logits)

        # Check finite difference gradient on tied embedding parameter matrix
        emb_param = model.embedding.weight
        analytical_grad = emb_param.grad.copy()

        eps = 1e-6
        max_rel_error = 0.0

        # Sample 5 entries from embedding weight matrix for central finite differences
        for r, c in [(0, 0), (2, 3), (4, 1), (7, 5), (9, 7)]:
            orig_val = float(emb_param.data[r, c])

            # f(x + eps)
            emb_param.data[r, c] = orig_val + eps
            model.sync_tied_weights()
            p_plus = softmax.forward(model.forward(tokens, use_cache=False))
            l_plus = float(loss_fn.forward(p_plus, targets))

            # f(x - eps)
            emb_param.data[r, c] = orig_val - eps
            model.sync_tied_weights()
            p_minus = softmax.forward(model.forward(tokens, use_cache=False))
            l_minus = float(loss_fn.forward(p_minus, targets))

            # Restore original weight
            emb_param.data[r, c] = orig_val
            model.sync_tied_weights()

            num_grad = (l_plus - l_minus) / (2.0 * eps)
            ana_grad = analytical_grad[r, c]

            rel_err = abs(num_grad - ana_grad) / (abs(num_grad) + abs(ana_grad) + 1e-12)
            max_rel_error = max(max_rel_error, rel_err)

        self.assertLess(max_rel_error, 1e-5)


if __name__ == "__main__":
    unittest.main()
