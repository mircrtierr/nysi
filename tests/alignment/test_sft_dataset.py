"""
Unit tests for SFTDataset, SFTDataLoader, and response-only loss masking.
"""

import unittest
from nysi.alignment.data import Conversation, Message
from nysi.alignment.sft_dataset import SFTDataLoader, SFTDataset


class TestSFTDataset(unittest.TestCase):

    def test_response_only_loss_masking(self) -> None:
        conv = Conversation(messages=[
            Message(role="system", content="System instruction text"),
            Message(role="user", content="User prompt question"),
            Message(role="assistant", content="Assistant output response"),
        ])

        dataset = SFTDataset([conv], tokenizer=None, max_seq_len=128)
        self.assertEqual(len(dataset), 1)

        ex = dataset[0]
        self.assertGreater(ex.supervised_tokens, 0)
        self.assertGreater(ex.masked_tokens, 0)
        self.assertEqual(ex.total_tokens, len(ex.input_ids))

        # Check mask values are strictly binary 0 or 1
        import numpy as np
        self.assertTrue(np.all(np.isin(ex.loss_mask, [0.0, 1.0])))

    def test_sft_dataloader_batching(self) -> None:
        convs = [
            Conversation(messages=[Message(role="user", content=f"User {i}"), Message(role="assistant", content=f"Output {i}")])
            for i in range(5)
        ]
        dataset = SFTDataset(convs, max_seq_len=64)
        loader = SFTDataLoader(dataset, batch_size=2, shuffle=False)

        batches = list(loader)
        self.assertEqual(len(batches), 3)  # 2 + 2 + 1
        self.assertEqual(batches[0].inputs.shape, (2, 64))


if __name__ == "__main__":
    unittest.main()
