"""
Unit tests for OverfittingTestHarness.
"""

import unittest
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.research.overfitting_test import OverfittingTestHarness


class TestOverfitting(unittest.TestCase):

    def test_overfitting_harness_convergence(self) -> None:
        ffn = FeedForwardNetwork(d_model=16, seed=42)
        rep = OverfittingTestHarness.run_overfitting_test(ffn, num_steps=40, lr=1e-2)

        self.assertLess(rep.final_loss, rep.initial_loss)
        self.assertTrue(rep.overfit_success)


if __name__ == "__main__":
    unittest.main()
