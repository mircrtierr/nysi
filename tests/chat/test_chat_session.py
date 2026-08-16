"""
Unit tests for ChatSession, multi-turn message handling, response generation, and JSON history export/import.
"""

import os
import shutil
import tempfile
import unittest
from nysi.chat.session import ChatSession
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestChatSession(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello NYSI assistant conversational session test corpus."], vocab_size=self.vocab_size)

        self.model = TransformerLanguageModel(vocab_size=self.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        self.generator = TextGenerator(self.model, self.tokenizer)
        self.session = ChatSession(system_prompt="You are NYSI assistant.")

    def test_message_management_and_clear(self) -> None:
        self.assertEqual(len(self.session.messages), 1)  # System prompt
        self.session.add_user_message("Hello")
        self.session.add_assistant_message("Hi there!")
        self.assertEqual(len(self.session.messages), 3)

        self.session.clear()
        self.assertEqual(len(self.session.messages), 1)
        self.assertEqual(self.session.messages[0].role, "system")

    def test_generate_response_appends_to_history(self) -> None:
        self.session.add_user_message("What is 2 + 2?")
        cfg = GenerationConfig(max_new_tokens=5, seed=42)
        resp = self.session.generate_response(self.generator, config=cfg)

        self.assertIsInstance(resp, str)
        self.assertEqual(len(self.session.messages), 3)
        self.assertEqual(self.session.messages[-1].role, "assistant")
        self.assertEqual(self.session.messages[-1].content, resp)

    def test_export_and_import_history_json(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            self.session.add_user_message("Question 1")
            self.session.add_assistant_message("Answer 1")

            save_path = os.path.join(temp_dir, "history.json")
            self.session.export_history(save_path)

            new_session = ChatSession(system_prompt="Different system")
            new_session.load_history(save_path)

            self.assertEqual(new_session.system_prompt, "You are NYSI assistant.")
            self.assertEqual(len(new_session.messages), 3)
            self.assertEqual(new_session.messages[1].content, "Question 1")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
