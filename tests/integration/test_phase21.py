"""
Comprehensive Integration Tests for NYSI Phase 21 Subsystems.
"""

import unittest
from nysi.research.phase21_benchmark import Phase21MasterBenchmark


class TestPhase21Integration(unittest.TestCase):

    def test_master_benchmark_execution(self) -> None:
        report = Phase21MasterBenchmark.run_all()

        self.assertGreater(report.dataset_pipeline_stats["total_tokens_count"], 0)
        self.assertGreater(len(report.gradient_verification_reports), 0)
        self.assertTrue(report.overfitting_test_report["overfit_success"])
        self.assertGreater(len(report.lm_benchmark_rows), 2)
        self.assertGreater(len(report.experimental_matrix_rows), 3)


if __name__ == "__main__":
    unittest.main()
