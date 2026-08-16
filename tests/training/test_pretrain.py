"""
Unit tests for PretrainingEngine training loop and validation integration.
"""

import shutil
import tempfile
import unittest
import numpy as np
from nysi.data.sharding import ShardedTokenDataset, TokenShard
from nysi.training.config import PretrainingConfig
from nysi.training.pretrain import PretrainingEngine


class TestPretrain(unittest.TestCase):

    def test_pretraining_engine_execution(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            tokens = np.random.randint(0, 50, size=200, dtype=np.int64)
            shard = TokenShard(shard_id=0, token_ids=tokens)
            dataset = ShardedTokenDataset(shards=[shard], seq_len=16, val_ratio=0.2, seed=42)

            cfg = PretrainingConfig(
                vocab_size=50,
                d_model=16,
                num_heads=2,
                num_layers=1,
                max_seq_len=16,
                total_steps=10,
                checkpoint_dir=temp_dir,
                seed=42,
            )

            engine = PretrainingEngine(cfg)
            history = engine.train(dataset)

            self.assertEqual(len(history.metrics_list), 10)
            self.assertIsNotNone(history.metrics_list[-1].training_loss)
            self.assertFalse(np.isnan(history.metrics_list[-1].training_loss))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
