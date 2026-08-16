"""
Unit tests for ConversationNormalizer, ConversationFormatter, and ConversationTemplate.
"""

import unittest
from nysi.alignment.data import Conversation, Message
from nysi.alignment.formatting import ConversationFormatter, ConversationNormalizer, ConversationTemplate


class TestFormatting(unittest.TestCase):

    def test_conversation_normalizer(self) -> None:
        raw_text = "Line 1\r\nLine 2   \n\n\n\nLine 3"
        cleaned = ConversationNormalizer.normalize_text(raw_text)
        self.assertNotIn("\r", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

        conv = Conversation(messages=[
            Message(role="user", content="  Hello  \r\n World  "),
            Message(role="assistant", content="Response"),
        ])
        norm_conv = ConversationNormalizer.normalize_conversation(conv)
        self.assertEqual(norm_conv.messages[0].content, "Hello\n World")

    def test_conversation_formatter_segments(self) -> None:
        template = ConversationTemplate()
        conv = Conversation(messages=[
            Message(role="system", content="Sys prompt"),
            Message(role="user", content="User prompt"),
            Message(role="assistant", content="Assistant response"),
        ])

        full_text, segments = ConversationFormatter.format_conversation(conv, template=template)
        self.assertIn("<SYSTEM>", full_text)
        self.assertIn("<USER>", full_text)
        self.assertIn("<ASSISTANT>", full_text)

        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0].role, "system")
        self.assertEqual(segments[1].role, "user")
        self.assertEqual(segments[2].role, "assistant")
        self.assertGreater(segments[2].end_char, segments[2].start_char)


if __name__ == "__main__":
    unittest.main()
