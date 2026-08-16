"""
Unit tests for AlignmentEvaluator.
"""

import unittest
from nysi.alignment.data import Conversation, Message
from nysi.alignment.dpo import DPOExample
from nysi.alignment.evaluation import AlignmentEvaluator
from nysi.alignment.sft_dataset import SFTDataLoader, SFTDataset
from nysi.nn.language_model import TransformerLanguageModel


class TestEvaluation(unittest.TestCase):

    def test_alignment_evaluator_sft_and_preference(self) -> None:
        model = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)
        conv = Conversation(messages=[Message(role="user", content="Q"), Message(role="assistant", content="Answer")])

        dataset = SFTDataset([conv], max_seq_len=32)
        loader = SFTDataLoader(dataset, batch_size=1)

        evaluator = AlignmentEvaluator()
        loss, ppl, acc = evaluator.evaluate_sft(model, loader)

        self.assertGreater(loss, 0.0)
        self.assertGreater(ppl, 1.0)
        self.assertGreaterEqual(acc, 0.0)

        # Evaluate preferences
        dpo_ex = DPOExample(chosen=dataset[0], rejected=dataset[0])
        pref_acc, margin = evaluator.evaluate_preference(model, model, [dpo_ex])

        self.assertGreaterEqual(pref_acc, 0.0)
        self.assertIsNotNone(margin)


if __name__ == "__main__":
    unittest.main()
