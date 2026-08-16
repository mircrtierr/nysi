"""
Unit tests for ContextManager, headroom reservation, and truncation policies.
"""

import unittest
from nysi.alignment.data import Message
from nysi.inference.context import ContextManager, ContextOverflowError
from nysi.tokenizer.bpe import BPETokenizer


class TestContext(unittest.TestCase):

    def setUp(self) -> None:
        self.tokenizer = BPETokenizer(vocab_size=256)
        self.tokenizer.train(["Hello world NYSI context test."], vocab_size=256)

    def test_context_manager_within_budget(self) -> None:
        mgr = ContextManager(max_context_length=128, reserve_headroom=32)
        msgs = [
            Message(role="system", content="System prompt"),
            Message(role="user", content="User message"),
        ]
        truncated = mgr.truncate_messages(msgs, self.tokenizer)
        self.assertEqual(len(truncated), 2)

    def test_context_manager_truncate_oldest(self) -> None:
        mgr = ContextManager(max_context_length=30, reserve_headroom=10, truncation_policy="truncate_oldest")
        msgs = [
            Message(role="system", content="System prompt"),
            Message(role="user", content="Long user message 1 that takes space"),
            Message(role="assistant", content="Long assistant response that takes space"),
            Message(role="user", content="Recent query"),
        ]
        truncated = mgr.truncate_messages(msgs, self.tokenizer)

        # System prompt preserved
        self.assertEqual(truncated[0].role, "system")
        self.assertLess(len(truncated), len(msgs))

    def test_context_manager_reject_policy(self) -> None:
        mgr = ContextManager(max_context_length=20, reserve_headroom=10, truncation_policy="reject")
        msgs = [
            Message(role="user", content="Very long user prompt that exceeds context headroom limit"),
        ]
        with self.assertRaises(ContextOverflowError):
            mgr.truncate_messages(msgs, self.tokenizer)


if __name__ == "__main__":
    unittest.main()
