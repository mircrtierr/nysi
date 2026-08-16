"""
Unit tests for split_instruction_dataset and prompt-level deduplication.
"""

import unittest
from nysi.alignment.data import Conversation, Message
from nysi.alignment.splits import split_instruction_dataset


class TestSplits(unittest.TestCase):

    def test_split_instruction_dataset_prompt_leakage_prevention(self) -> None:
        convs = [
            Conversation(messages=[Message(role="user", content=f"Prompt {i}"), Message(role="assistant", content=f"Resp {i}")])
            for i in range(10)
        ]
        # Add a duplicate prompt with different response
        convs.append(Conversation(messages=[Message(role="user", content="Prompt 0"), Message(role="assistant", content="Resp 0 alt")]))

        train_c, val_c, test_c = split_instruction_dataset(convs, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)

        train_prompts = set(m.content for c in train_c for m in c.messages if m.role == "user")
        val_prompts = set(m.content for c in val_c for m in c.messages if m.role == "user")

        # Zero leakage: train_prompts and val_prompts must be disjoint
        self.assertEqual(len(train_prompts.intersection(val_prompts)), 0)


if __name__ == "__main__":
    unittest.main()
