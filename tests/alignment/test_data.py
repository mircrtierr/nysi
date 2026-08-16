"""
Unit tests for Instruction data model, Message, Conversation, and InstructionCorpus.
"""

import json
import os
import shutil
import tempfile
import unittest
from nysi.alignment.data import Conversation, InstructionCorpus, InstructionExample, Message


class TestData(unittest.TestCase):

    def test_message_validation(self) -> None:
        msg = Message(role="user", content="Hello NYSI")
        self.assertEqual(msg.role, "user")
        self.assertFalse(msg.is_empty())

        with self.assertRaises(ValueError):
            Message(role="invalid_role", content="Text")

    def test_conversation_validation_and_id(self) -> None:
        msgs = [
            Message(role="system", content="System prompt"),
            Message(role="user", content="User prompt"),
            Message(role="assistant", content="Assistant output"),
        ]
        conv = Conversation(messages=msgs)
        self.assertIsNotNone(conv.conversation_id)
        self.assertEqual(len(conv.messages), 3)

        # Missing assistant message failure
        with self.assertRaises(ValueError):
            Conversation(messages=[Message(role="user", content="User prompt")])

    def test_instruction_example_conversion(self) -> None:
        ex = InstructionExample(
            instruction="What is 2 + 2?",
            output="4",
            system="System msg",
        )
        conv = ex.to_conversation()
        self.assertEqual(len(conv.messages), 3)
        self.assertEqual(conv.messages[0].role, "system")
        self.assertEqual(conv.messages[1].role, "user")
        self.assertEqual(conv.messages[2].role, "assistant")


if __name__ == "__main__":
    unittest.main()
