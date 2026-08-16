"""
Unit tests for PreferenceExample validation and PreferenceCorpus.
"""

import unittest
from nysi.alignment.preference import PreferenceExample


class TestPreference(unittest.TestCase):

    def test_preference_example_validation(self) -> None:
        pref = PreferenceExample(prompt="Prompt", chosen="Chosen response", rejected="Rejected response")
        self.assertIsNotNone(pref.example_id)

        # Equal chosen and rejected fails
        with self.assertRaises(ValueError):
            PreferenceExample(prompt="Prompt", chosen="Same text", rejected="Same text")

        # Empty prompt fails
        with self.assertRaises(ValueError):
            PreferenceExample(prompt="   ", chosen="Chosen", rejected="Rejected")


if __name__ == "__main__":
    unittest.main()
