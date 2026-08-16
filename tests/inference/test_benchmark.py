"""
Unit tests for InferenceBenchmark execution and results table formatting.
"""

import unittest
from nysi.inference.benchmark import InferenceBenchmark


class TestBenchmark(unittest.TestCase):

    def test_benchmark_single_model(self) -> None:
        res = InferenceBenchmark.benchmark_model("TestTiny", vocab_size=256, d_model=16, num_heads=2, num_layers=1, max_new_tokens=5)
        self.assertEqual(res.name, "TestTiny")
        self.assertGreater(res.parameter_count, 0)
        self.assertGreater(res.generation_tokens_per_sec, 0.0)
        self.assertGreater(res.time_to_first_token_ms, 0.0)

    def test_benchmark_format_results_table(self) -> None:
        res = InferenceBenchmark.benchmark_model("TestTiny", vocab_size=256, d_model=16, num_heads=2, num_layers=1, max_new_tokens=5)
        tbl = InferenceBenchmark.format_results_table([res])
        self.assertIn("| **TestTiny** |", tbl)
        self.assertIn("Prompt Tok/s", tbl)


if __name__ == "__main__":
    unittest.main()
