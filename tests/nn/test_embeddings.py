"""
Unit & Integration Tests for Token Embedding Layer.
"""

import unittest
import numpy as np

from nysi.nn.embeddings import Embedding
from nysi.nn.grad_check import check_gradient
from nysi.nn.losses import MSELoss
from nysi.nn.optimizers import SGD
from nysi.tokenizer import BPETokenizer


class TestEmbeddingLayer(unittest.TestCase):

    def test_initialization_shape_and_parameters(self) -> None:
        emb = Embedding(num_embeddings=100, embedding_dim=16, seed=42)
        self.assertEqual(emb.weight.shape, (100, 16))
        self.assertEqual(len(emb.parameters()), 1)
        self.assertIs(emb.parameters()[0], emb.weight)

    def test_deterministic_initialization(self) -> None:
        emb1 = Embedding(num_embeddings=50, embedding_dim=8, seed=123)
        emb2 = Embedding(num_embeddings=50, embedding_dim=8, seed=123)
        np.testing.assert_array_equal(emb1.weight.data, emb2.weight.data)

    def test_single_and_sequence_lookup_1d(self) -> None:
        emb = Embedding(num_embeddings=20, embedding_dim=8, seed=42)
        token_ids = [3, 7, 0]
        out = emb.forward(token_ids)
        self.assertEqual(out.shape, (3, 8))
        np.testing.assert_array_equal(out[0], emb.weight.data[3])
        np.testing.assert_array_equal(out[1], emb.weight.data[7])
        np.testing.assert_array_equal(out[2], emb.weight.data[0])

    def test_batched_lookup_2d(self) -> None:
        emb = Embedding(num_embeddings=20, embedding_dim=8, seed=42)
        batch_ids = [[1, 2, 3], [4, 5, 6]]
        out = emb.forward(batch_ids)
        self.assertEqual(out.shape, (2, 3, 8))
        np.testing.assert_array_equal(out[0, 0], emb.weight.data[1])
        np.testing.assert_array_equal(out[1, 2], emb.weight.data[6])

    def test_repeated_token_gradient_accumulation(self) -> None:
        """
        Verifies that gradients for repeated token IDs in an input sequence
        accumulate in-place into self.weight.grad.
        Input: [5, 2, 5] with incoming gradients [g1, g2, g3]
        Expected: grad[5] == g1 + g3, grad[2] == g2
        """
        emb = Embedding(num_embeddings=10, embedding_dim=4, seed=42)
        emb.zero_grad()

        token_ids = np.array([5, 2, 5])
        _ = emb.forward(token_ids)

        g1 = np.array([1.0, 2.0, 3.0, 4.0])
        g2 = np.array([0.5, -0.5, 1.5, -1.5])
        g3 = np.array([10.0, 20.0, 30.0, 40.0])
        grad_output = np.array([g1, g2, g3])

        emb.backward(grad_output)

        np.testing.assert_allclose(emb.weight.grad[5], g1 + g3)
        np.testing.assert_allclose(emb.weight.grad[2], g2)
        np.testing.assert_array_equal(emb.weight.grad[0], np.zeros(4))

    def test_gradient_shape(self) -> None:
        emb = Embedding(num_embeddings=15, embedding_dim=6, seed=42)
        token_ids = np.array([[1, 2], [3, 4]])
        _ = emb.forward(token_ids)
        grad_output = np.ones((2, 2, 6))
        emb.backward(grad_output)
        self.assertEqual(emb.weight.grad.shape, (15, 6))

    def test_invalid_negative_token_ids(self) -> None:
        emb = Embedding(num_embeddings=10, embedding_dim=4)
        with self.assertRaises(ValueError):
            emb.forward([1, -2, 3])

    def test_out_of_range_token_ids(self) -> None:
        emb = Embedding(num_embeddings=10, embedding_dim=4)
        with self.assertRaises(ValueError):
            emb.forward([1, 10, 3])

    def test_non_integer_token_ids(self) -> None:
        emb = Embedding(num_embeddings=10, embedding_dim=4)
        with self.assertRaises(TypeError):
            emb.forward([1.5, 2.0])

    def test_optimizer_integration(self) -> None:
        emb = Embedding(num_embeddings=10, embedding_dim=4, seed=42)
        opt = SGD(emb.parameters(), lr=0.1)

        original_weight_5 = emb.weight.data[5].copy()
        _ = emb.forward([5])
        emb.backward(np.array([[1.0, 1.0, 1.0, 1.0]]))

        opt.step()
        np.testing.assert_allclose(emb.weight.data[5], original_weight_5 - 0.1 * np.ones(4))

    def test_numerical_gradient_checking(self) -> None:
        """
        Verifies analytical embedding weight gradients against finite-difference numerical gradients.
        """
        emb = Embedding(num_embeddings=10, embedding_dim=4, seed=42)
        loss_fn = MSELoss()
        token_ids = np.array([5, 2, 5, 1])
        targets = np.random.default_rng(42).normal(size=(4, 4))

        passed, errors = check_gradient(emb, loss_fn, token_ids, targets, eps=1e-5, threshold=1e-5)
        self.assertTrue(passed, f"Embedding numerical gradient check failed. Errors: {errors}")
        self.assertLess(max(errors), 1e-5)

    def test_tokenizer_to_embedding_integration_pipeline(self) -> None:
        """
        Demonstrates text -> Byte-Level BPE -> Token IDs -> Embedding vectors pipeline.
        """
        tokenizer = BPETokenizer(vocab_size=300)
        tokenizer.train("Hello NYSI world!")

        text = "Hello NYSI"
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        emb = Embedding(num_embeddings=len(tokenizer.vocab), embedding_dim=16, seed=42)
        vectors = emb.forward(token_ids)

        self.assertEqual(vectors.shape, (len(token_ids), 16))
        self.assertFalse(np.isnan(vectors).any())


if __name__ == "__main__":
    unittest.main()
