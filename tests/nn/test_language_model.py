"""
Comprehensive Unit & Integration Tests for Transformer Language Model.
"""

import unittest
import numpy as np

from nysi.nn.grad_check import check_gradient
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.losses import CrossEntropyLoss, MSELoss
from nysi.tokenizer import BPETokenizer


class TestTransformerLanguageModel(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_1_initialization_and_attributes(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=300,
            d_model=16,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            max_len=128,
            causal=True,
            seed=42,
        )
        self.assertEqual(model.vocab_size, 300)
        self.assertEqual(model.d_model, 16)
        self.assertEqual(model.num_heads, 4)
        self.assertEqual(model.num_layers, 2)
        self.assertEqual(model.d_ff, 64)
        self.assertEqual(model.max_len, 128)
        self.assertTrue(model.causal)

    def test_2_invalid_configurations(self) -> None:
        with self.assertRaises(ValueError):
            TransformerLanguageModel(vocab_size=0, d_model=16, num_heads=4, num_layers=2)
        with self.assertRaises(ValueError):
            TransformerLanguageModel(vocab_size=100, d_model=10, num_heads=3, num_layers=2)
        with self.assertRaises(ValueError):
            TransformerLanguageModel(vocab_size=100, d_model=16, num_heads=4, num_layers=0)

    def test_3_parameter_count_mathematical_verification(self) -> None:
        V, D, L, d_ff = 300, 16, 2, 64
        model = TransformerLanguageModel(
            vocab_size=V,
            d_model=D,
            num_heads=4,
            num_layers=L,
            d_ff=d_ff,
            seed=42,
        )

        # Theoretical parameter count formula calculation:
        # Embedding: V * D = 300 * 16 = 4800
        # Stack per Block: 12 * D^2 + 13 * D = 12(256) + 13(16) = 3280
        # Stack (L=2 Blocks): 2 * 3280 = 6560
        # Final LN: 2 * D = 32
        # LM Head: D * V + V = 16 * 300 + 300 = 5100
        # Total = 4800 + 6560 + 32 + 5100 = 16492
        expected_count = (V * D) + L * (12 * (D ** 2) + 13 * D) + (2 * D) + (D * V + V)
        actual_count = model.parameter_count()

        self.assertEqual(actual_count, expected_count)
        self.assertEqual(actual_count, 16492)

    def test_4_1d_and_2d_token_ids_forward(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=100,
            d_model=16,
            num_heads=4,
            num_layers=2,
            seed=42,
        )
        token_1d = np.array([5, 12, 45, 89], dtype=int)
        logits_1d = model.forward(token_1d)
        self.assertEqual(logits_1d.shape, (4, 100))

        token_2d = np.array([
            [5, 12, 45, 89],
            [1, 2, 3, 4],
        ], dtype=int)
        logits_2d = model.forward(token_2d)
        self.assertEqual(logits_2d.shape, (2, 4, 100))

    def test_5_causal_masking_across_all_blocks(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=50,
            d_model=8,
            num_heads=2,
            num_layers=2,
            causal=True,
            seed=42,
        )
        token_ids = np.array([1, 2, 3, 4], dtype=int)
        _ = model.forward(token_ids)

        for block in model.stack.blocks:
            attn = block.attention.attention_weights  # (2, 4, 4)
            for h in range(2):
                for i in range(4):
                    for j in range(4):
                        if j > i:
                            self.assertLess(attn[h, i, j], 1e-6)

    def test_6_parameter_exposure_no_duplicates(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=50,
            d_model=8,
            num_heads=2,
            num_layers=2,
            seed=42,
        )
        params = model.parameters()
        # Ensure all elements are unique Tensor instances
        param_ids = [id(p) for p in params]
        self.assertEqual(len(param_ids), len(set(param_ids)))

    def test_7_out_of_range_token_ids_raise_value_error(self) -> None:
        model = TransformerLanguageModel(vocab_size=50, d_model=8, num_heads=2, num_layers=1)
        with self.assertRaises(ValueError):
            model.forward(np.array([1, 2, 100]))  # 100 >= vocab_size
        with self.assertRaises(ValueError):
            model.forward(np.array([-1, 2, 5]))   # -1 < 0

    def test_8_sequence_length_exceeds_maxlen_raises_value_error(self) -> None:
        model = TransformerLanguageModel(vocab_size=50, d_model=8, num_heads=2, num_layers=1, max_len=4)
        with self.assertRaises(ValueError):
            model.forward(np.array([1, 2, 3, 4, 5]))  # length 5 > max_len 4

    def test_9_numerical_stability(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=100,
            d_model=16,
            num_heads=4,
            num_layers=2,
            seed=42,
        )
        token_ids = np.random.randint(0, 100, size=(4, 10))
        logits = model.forward(token_ids)
        self.assertFalse(np.isnan(logits).any())
        self.assertFalse(np.isinf(logits).any())

    def test_10_finite_difference_gradient_checks(self) -> None:
        """Verifies analytical gradients of sublayers against finite differences on small model."""
        model = TransformerLanguageModel(
            vocab_size=17,
            d_model=8,
            num_heads=2,
            num_layers=2,
            d_ff=16,
            max_len=16,
            causal=True,
            seed=43,
        )
        loss_fn = MSELoss()
        token_ids = np.array([1, 4, 8, 12], dtype=int)
        Y_logits_target = np.random.default_rng(43).normal(size=(4, 17))

        # Check LM Head parameter gradients
        passed, errors = check_gradient(
            model.lm_head,
            loss_fn,
            model.stack.forward(model.positional.forward(model.embedding.forward(token_ids))),
            Y_logits_target,
            eps=1e-7,
            threshold=1e-5,
        )
        self.assertTrue(passed, f"LM Head gradient check failed. Max Rel Error: {max(errors):.2e}")
        self.assertLess(max(errors), 1e-5)

    def test_11_tokenizer_integration(self) -> None:
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI deep learning transformer language model architecture!")

        text = "Hello NYSI"
        token_ids = np.array(tokenizer.encode(text, add_special_tokens=False), dtype=int)

        model = TransformerLanguageModel(
            vocab_size=len(tokenizer.vocab),
            d_model=16,
            num_heads=4,
            num_layers=2,
            seed=42,
        )

        logits = model.forward(token_ids)
        self.assertEqual(logits.shape, (len(token_ids), len(tokenizer.vocab)))

    def test_12_cross_entropy_loss_next_token_targets(self) -> None:
        """
        Next-token prediction target integration:
            Input sequence:  [t0, t1, t2, t3]
            Target sequence: [t1, t2, t3, t4]
        Computes CrossEntropyLoss, performs manual backpropagation, and asserts parameter gradients.
        """
        model = TransformerLanguageModel(
            vocab_size=20,
            d_model=8,
            num_heads=2,
            num_layers=2,
            seed=42,
        )
        loss_fn = CrossEntropyLoss()

        input_tokens = np.array([1, 5, 10, 15], dtype=int)
        target_tokens = np.array([5, 10, 15, 18], dtype=int)

        model.zero_grad()
        logits = model.forward(input_tokens)

        # Convert raw logits to probabilities via Softmax for CrossEntropyLoss
        probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)

        loss = loss_fn.forward(probs, target_tokens)
        self.assertGreater(loss, 0.0)

        grad_loss = loss_fn.backward()
        grad_tokens = model.backward(grad_loss)

        # Embedding returns None for discrete integer input gradients
        self.assertIsNone(grad_tokens)

        # Verify all parameter Tensors receive non-zero gradients
        for param in model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(np.any(param.grad != 0))


if __name__ == "__main__":
    unittest.main()
