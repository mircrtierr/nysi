"""
Unit tests for TrainingMetrics, TrainingHistory, perplexity overflow safety, and JSON/CSV export.
"""

import shutil
import tempfile
import unittest
from nysi.training.metrics import TrainingHistory, TrainingMetrics, compute_perplexity


class TestMetrics(unittest.TestCase):

    def test_compute_perplexity_overflow_safety(self) -> None:
        ppl_normal = compute_perplexity(1.0)
        self.assertAlmostEqual(ppl_normal, 2.7182818, places=4)

        # Extreme loss overflow protection
        ppl_extreme = compute_perplexity(1000.0)
        self.assertFalse(math_isnan_or_inf(ppl_extreme))
        self.assertLessEqual(ppl_extreme, 1e9)

    def test_training_history_json_and_csv_export(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            history = TrainingHistory()
            m1 = TrainingMetrics(step=1, epoch=0, training_loss=2.5, learning_rate=1e-3)
            m2 = TrainingMetrics(step=2, epoch=0, training_loss=1.8, learning_rate=9e-4)
            history.add(m1)
            history.add(m2)

            json_path = f"{temp_dir}/history.json"
            csv_path = f"{temp_dir}/history.csv"

            history.save_json(json_path)
            history.save_csv(csv_path)

            fresh_history = TrainingHistory()
            fresh_history.load_json(json_path)

            self.assertEqual(len(fresh_history.metrics_list), 2)
            self.assertEqual(fresh_history.metrics_list[0].step, 1)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def math_isnan_or_inf(val: float) -> bool:
    import math
    return math.isnan(val) or math.isinf(val)


if __name__ == "__main__":
    unittest.main()
