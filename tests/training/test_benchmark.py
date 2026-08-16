"""
Unit tests for ScalingBenchmark V2 system.
"""

import unittest
from nysi.training.benchmark import ScalingBenchmark


class TestBenchmark(unittest.TestCase):

    def test_scaling_benchmark_execution(self) -> None:
        benchmark = ScalingBenchmark()
        results = benchmark.run_benchmark(steps=3, vocab_size=50, seq_len=16, seed=42)

        self.assertEqual(len(results), 4)
        self.assertEqual(results[0].model_name, "Tiny")
        self.assertEqual(results[1].model_name, "Small")
        self.assertEqual(results[2].model_name, "Medium")
        self.assertEqual(results[3].model_name, "Large")

        # Verify parameter scaling order
        self.assertLess(results[0].parameter_count, results[1].parameter_count)
        self.assertLess(results[1].parameter_count, results[2].parameter_count)
        self.assertLess(results[2].parameter_count, results[3].parameter_count)


if __name__ == "__main__":
    unittest.main()
