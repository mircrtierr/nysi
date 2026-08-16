"""
Unit tests for ExperimentTracker metadata persistence and history logging.
"""

import shutil
import tempfile
import unittest
from nysi.training.config import PretrainingConfig
from nysi.training.experiment import ExperimentSummary, ExperimentTracker
from nysi.training.metrics import TrainingHistory, TrainingMetrics


class TestExperiment(unittest.TestCase):

    def test_experiment_tracker_logging(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            tracker = ExperimentTracker(experiment_id="test_exp_01", experiments_dir=temp_dir)
            cfg = PretrainingConfig(d_model=32)
            tracker.log_config(cfg)

            history = TrainingHistory()
            history.add(TrainingMetrics(step=1, epoch=0, training_loss=3.0))
            tracker.log_history(history)

            summary = ExperimentSummary(
                experiment_id="test_exp_01",
                timestamp="2026-08-15 20:00:00",
                model_name="NYSI_32d_2l",
                parameter_count=1000,
                total_training_tokens=5000,
                final_training_loss=3.0,
                final_validation_loss=3.2,
                final_perplexity=20.08,
                tokens_per_second=1000.0,
                training_duration_sec=5.0,
                checkpoint_path="/tmp/ckpt.pkl",
            )
            tracker.log_summary(summary)

            loaded_summary = tracker.load_summary(tracker.exp_dir)
            self.assertEqual(loaded_summary.experiment_id, "test_exp_01")
            self.assertEqual(loaded_summary.parameter_count, 1000)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
