"""
Sanity test verifying model overfitting convergence on a tiny repeated corpus.
"""

import shutil
import tempfile
import unittest
import numpy as np
from nysi.data.sharding import ShardedTokenDataset, TokenShard
from nysi.training.config import PretrainingConfig
from nysi.training.pretrain import PretrainingEngine


class TestOverfit(unittest.TestCase):

    def test_overfitting_sanity_test(self) -> None:
        """
        OVERFITTING SANITY TEST:
        Verifies that PretrainingEngine converges and reduces training loss on a tiny corpus.
        """
        temp_dir = tempfile.mkdtemp()
        try:
            tokens = np.array([1, 2, 3, 4, 5, 1, 2, 3, 4, 5] * 10, dtype=np.int64)
            shard = TokenShard(shard_id=0, token_ids=tokens)
            dataset = ShardedTokenDataset(shards=[shard], seq_len=8, val_ratio=0.1, seed=42)

            cfg = PretrainingConfig(
                vocab_size=10,
                d_model=16,
                num_heads=2,
                num_layers=1,
                d_ff=32,
                max_seq_len=8,
                batch_size=2,
                learning_rate=3e-3,
                warmup_steps=5,
                total_steps=40,
                checkpoint_dir=temp_dir,
                seed=42,
            )

            engine = PretrainingEngine(cfg)
            history = engine.train(dataset)

            initial_loss = history.metrics_list[0].training_loss
            final_loss = history.metrics_list[-1].training_loss

            self.assertGreater(initial_loss, final_loss)
            self.assertLess(final_loss, 1.5)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
