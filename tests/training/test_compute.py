"""
Unit tests for ComputeEstimator FLOPs formulations and memory footprint calculations.
"""

import unittest
from nysi.training.compute import ComputeEstimator


class TestCompute(unittest.TestCase):

    def test_compute_estimator_calculations(self) -> None:
        est = ComputeEstimator.estimate(parameter_count=1000, total_tokens=500)

        self.assertEqual(est.forward_flops_per_token, 2000.0)
        self.assertEqual(est.backward_flops_per_token, 4000.0)
        self.assertEqual(est.total_flops_per_token, 6000.0)
        self.assertEqual(est.total_training_flops, 3000000.0)
        self.assertGreater(est.estimated_total_memory_mb, 0.0)


if __name__ == "__main__":
    unittest.main()
