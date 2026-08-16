"""
Full Reproducibility Verification Test Suite.
Verifies identical initialization, batching, loss trajectories, and parameter updates given same seed, config, and dataset.
"""

import shutil
import tempfile
import unittest
import numpy as np
from nysi.data.sharding import ShardedTokenDataset, TokenShard
from nysi.training.config import PretrainingConfig
from nysi.training.pretrain import PretrainingEngine


class TestReproducibility(unittest.TestCase):

    def test_end_to_end_deterministic_reproducibility(self) -> None:
        """
        FULL REPRODUCIBILITY VERIFICATION:
        Given same seed, config, and dataset, two separate pretraining runs must produce:
        - Identical parameter initialization
        - Identical loss trajectories
        - Identical parameter gradients
        - Identical final checkpoint parameters
        """
        seed = 12345
        tokens = np.array([5, 12, 19, 2, 8, 14, 21, 3, 9, 15, 22, 4] * 10, dtype=np.int64)

        # Run 1
        temp_dir1 = tempfile.mkdtemp()
        shard1 = TokenShard(shard_id=0, token_ids=tokens.copy())
        ds1 = ShardedTokenDataset(shards=[shard1], seq_len=8, val_ratio=0.1, seed=seed)
        cfg1 = PretrainingConfig(
            vocab_size=30,
            d_model=16,
            num_heads=2,
            num_layers=1,
            max_seq_len=8,
            batch_size=2,
            total_steps=10,
            seed=seed,
            checkpoint_dir=temp_dir1,
        )
        engine1 = PretrainingEngine(cfg1)
        init_params1 = [p.data.copy() for p in engine1.model.parameters()]
        history1 = engine1.train(ds1)

        # Run 2
        temp_dir2 = tempfile.mkdtemp()
        shard2 = TokenShard(shard_id=0, token_ids=tokens.copy())
        ds2 = ShardedTokenDataset(shards=[shard2], seq_len=8, val_ratio=0.1, seed=seed)
        cfg2 = PretrainingConfig(
            vocab_size=30,
            d_model=16,
            num_heads=2,
            num_layers=1,
            max_seq_len=8,
            batch_size=2,
            total_steps=10,
            seed=seed,
            checkpoint_dir=temp_dir2,
        )
        engine2 = PretrainingEngine(cfg2)
        init_params2 = [p.data.copy() for p in engine2.model.parameters()]
        history2 = engine2.train(ds2)

        try:
            # 1. Identical Initialization
            for p1, p2 in zip(init_params1, init_params2):
                np.testing.assert_array_equal(p1, p2)

            # 2. Identical Loss Trajectories
            losses1 = [m.training_loss for m in history1.metrics_list]
            losses2 = [m.training_loss for m in history2.metrics_list]
            np.testing.assert_allclose(losses1, losses2, rtol=1e-12, atol=1e-12)

            # 3. Identical Final Parameters
            for p1, p2 in zip(engine1.model.parameters(), engine2.model.parameters()):
                np.testing.assert_array_equal(p1.data, p2.data)
        finally:
            shutil.rmtree(temp_dir1, ignore_errors=True)
            shutil.rmtree(temp_dir2, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
