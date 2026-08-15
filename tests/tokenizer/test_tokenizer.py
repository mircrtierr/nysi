"""
Comprehensive Unit & Regression Tests for NYSI Lossless Byte-Level BPE Tokenizer.
"""

import os
import tempfile
import unittest

from nysi.tokenizer.bpe import BPETokenizer
from nysi.tokenizer.special_tokens import SpecialToken
from nysi.tokenizer.vocabulary import Vocabulary


class TestBPETokenizer(unittest.TestCase):

    def setUp(self) -> None:
        self.corpus = "low lower lowest new newer newest"
        self.tokenizer = BPETokenizer(vocab_size=300)
        self.tokenizer.train(self.corpus, num_merges=6)

    def test_vocabulary_initialization_and_special_tokens(self) -> None:
        vocab = Vocabulary()
        # Special tokens
        self.assertEqual(vocab.get_id(SpecialToken.PAD), 0)
        self.assertEqual(vocab.get_id(SpecialToken.UNK), 1)
        self.assertEqual(vocab.get_id(SpecialToken.BOS), 2)
        self.assertEqual(vocab.get_id(SpecialToken.EOS), 3)

        # Base 256 bytes should start at ID 4
        self.assertEqual(vocab.get_id(b"a"), 4 + ord("a"))
        self.assertEqual(vocab.get_token(4 + ord("a")), b"a")

    def test_training_and_merges(self) -> None:
        tokenizer = BPETokenizer(vocab_size=300)
        merge_history = tokenizer.train(self.corpus, num_merges=3)
        self.assertEqual(len(merge_history), 3)
        self.assertTrue(tokenizer.is_trained)
        self.assertEqual(len(tokenizer.merges), 3)

    def test_encoding_with_special_tokens(self) -> None:
        encoded = self.tokenizer.encode("low", add_special_tokens=True)
        self.assertEqual(encoded[0], self.tokenizer.vocab.get_id(SpecialToken.BOS))
        self.assertEqual(encoded[-1], self.tokenizer.vocab.get_id(SpecialToken.EOS))

    def test_empty_input_handling(self) -> None:
        encoded_empty = self.tokenizer.encode("", add_special_tokens=False)
        self.assertEqual(encoded_empty, [])
        decoded_empty = self.tokenizer.decode([], skip_special_tokens=True)
        self.assertEqual(decoded_empty, "")

    def test_lossless_invariant_regression_cases(self) -> None:
        """
        Regression tests verifying the invariant:
        decode(encode(text)) == text
        across diverse text patterns (unseen characters, punctuation, whitespace, symbols, Unicode).
        """
        test_cases = [
            "lowest new lower unknown_word",
            "  leading and trailing whitespace  \n\ttabs and newlines",
            "punctuation! @#$%^&*()_+-=[]{}|;:'\",.<>/?`~",
            "foo_bar_baz_123_456",
            "Digits 0123456789 and numbers 3.14159",
            "MixedCase UPPERCASE lowercase NYSI_Ai_Engine",
            "repeated unknown characters: zzzzzzzz ???!!!!",
            "Unicode text: Hello 世界 🎉 🤖 🚀 ñ, é, ü, β, α",
            "Unseen corpus characters: xyz XYZ 98765 ###",
        ]

        for text in test_cases:
            encoded_ids = self.tokenizer.encode(text, add_special_tokens=False)
            decoded_text = self.tokenizer.decode(encoded_ids, skip_special_tokens=True)
            self.assertEqual(
                decoded_text,
                text,
                f"Lossless invariant failed for input: {text!r}",
            )

    def test_save_and_load_round_trip_invariant(self) -> None:
        """
        Verifies that save() and load() preserve 100% identical encoding and decoding
        behavior before and after serialization.
        """
        sample_texts = [
            "lowest new lower unknown_word",
            "Complex text with punctuation: hello_world! @123",
            "Unicode: 🎉 NYSI Tokenizer Engine",
        ]

        # Pre-save assertions
        original_encodings = [self.tokenizer.encode(t) for t in sample_texts]
        original_decodings = [self.tokenizer.decode(e) for e in original_encodings]

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "tokenizer.json")
            self.tokenizer.save(save_path)
            self.assertTrue(os.path.exists(save_path))

            loaded_tokenizer = BPETokenizer.load(save_path)
            self.assertTrue(loaded_tokenizer.is_trained)
            self.assertEqual(loaded_tokenizer.merges, self.tokenizer.merges)

            # Post-load assertions
            for idx, text in enumerate(sample_texts):
                loaded_encoded = loaded_tokenizer.encode(text)
                loaded_decoded = loaded_tokenizer.decode(loaded_encoded)

                self.assertEqual(loaded_encoded, original_encodings[idx])
                self.assertEqual(loaded_decoded, original_decodings[idx])
                self.assertEqual(loaded_decoded, text)

    def test_deterministic_behavior(self) -> None:
        t1 = BPETokenizer(vocab_size=300)
        m1 = t1.train(self.corpus, num_merges=4)

        t2 = BPETokenizer(vocab_size=300)
        m2 = t2.train(self.corpus, num_merges=4)

        self.assertEqual(m1, m2)
        self.assertEqual(t1.merges, t2.merges)
        self.assertEqual(t1.encode("lower"), t2.encode("lower"))

    def test_error_handling(self) -> None:
        untrained_tokenizer = BPETokenizer()
        with self.assertRaises(RuntimeError):
            untrained_tokenizer.encode("test")

        with self.assertRaises(RuntimeError):
            untrained_tokenizer.decode([0, 1])

        with self.assertRaises(RuntimeError):
            untrained_tokenizer.save("should_fail.json")

        with self.assertRaises(FileNotFoundError):
            BPETokenizer.load("non_existent_file.json")

        with self.assertRaises(ValueError):
            self.tokenizer.decode([99999])  # Non-existent token ID


if __name__ == "__main__":
    unittest.main()
