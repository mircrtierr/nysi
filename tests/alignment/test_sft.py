"""
Unit tests for SFTConfig, SFTTrainingEngine convergence on synthetic instruction datasets, and metrics tracking.
"""

import shutil
import tempfile
import unittest
from nysi.alignment.data import Conversation, Message
from nysi.alignment.sft import SFTConfig, SFTTrainingEngine
from nysi.alignment.sft_dataset import SFTDataset


class TestSFT(unittest.TestCase):

    def test_sft_training_engine_loss_reduction(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            convs = [
                Conversation(messages=[
                    Message(role="user", content=f"Question {i}"),
                    Message(role="assistant", content=f"Answer text {i}"),
                ])
                for i in range(4)
            ]
            dataset = SFTDataset(convs, max_seq_len=64)

            config = SFTConfig(
                vocab_size=256,
                d_model=16,
                num_heads=2,
                num_layers=1,
                d_ff=32,
                max_seq_len=64,
                batch_size=2,
                micro_batch_size=1,
                gradient_accumulation_steps=2,
                learning_rate=2e-3,
                warmup_steps=2,
                total_steps=10,
                checkpoint_dir=temp_dir,
            )

            engine = SFTTrainingEngine(config)
            history = engine.train(dataset)

            self.assertEqual(len(history.metrics_list), 10)
            init_loss = history.metrics_list[0].training_loss
            final_loss = history.metrics_list[-1].training_loss
            self.assertLess(final_loss, init_loss)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
