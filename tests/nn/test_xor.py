"""
Unit tests for end-to-end XOR learning demonstration.
"""

import unittest
import numpy as np
from nysi.nn.activations import ReLU, Softmax
from nysi.nn.layers import Linear
from nysi.nn.losses import CrossEntropyLoss
from nysi.nn.optimizers import SGD
from nysi.nn.sequential import Sequential


class TestXORLearning(unittest.TestCase):

    def test_xor_learning_convergence(self) -> None:
        X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
        Y = np.array([0, 1, 1, 0], dtype=int)

        np.random.seed(42)
        model = Sequential([
            Linear(2, 8, seed=42),
            ReLU(),
            Linear(8, 2, seed=43),
            Softmax(),
        ])

        loss_fn = CrossEntropyLoss()
        optimizer = SGD(model.parameters(), lr=0.5)

        initial_loss = loss_fn.forward(model.forward(X), Y)

        for _ in range(1500):
            optimizer.zero_grad()
            preds = model.forward(X)
            _ = loss_fn.forward(preds, Y)
            grad_loss = loss_fn.backward()
            model.backward(grad_loss)
            optimizer.step()

        final_preds = model.forward(X)
        final_loss = loss_fn.forward(final_preds, Y)
        predicted_classes = np.argmax(final_preds, axis=1)

        # Verification metrics
        self.assertLess(final_loss, initial_loss)
        self.assertLess(final_loss, 0.05)
        np.testing.assert_array_equal(predicted_classes, Y)


if __name__ == "__main__":
    unittest.main()
