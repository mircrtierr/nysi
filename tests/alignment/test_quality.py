"""
Unit tests for InstructionQualityFilter.
"""

import unittest
from nysi.alignment.data import Conversation, Message
from nysi.alignment.quality import InstructionQualityFilter


class TestQuality(unittest.TestCase):

    def test_instruction_quality_filter_rules(self) -> None:
        flt = InstructionQualityFilter(min_content_length=5)

        valid_conv = Conversation(messages=[
            Message(role="user", content="Valid user question"),
            Message(role="assistant", content="Valid assistant response"),
        ])
        ok, reason = flt.evaluate_conversation(valid_conv)
        self.assertTrue(ok)
        self.assertEqual(reason, "ACCEPTED")

        # Duplicate detection
        ok_dup, reason_dup = flt.evaluate_conversation(valid_conv)
        self.assertFalse(ok_dup)
        self.assertIn("DUPLICATE", reason_dup)


if __name__ == "__main__":
    unittest.main()
