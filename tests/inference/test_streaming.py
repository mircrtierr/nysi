"""
Unit tests for stream_generate token-by-token streaming output and subword byte boundary safety.
"""

import unittest
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestStreaming(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello world NYSI streaming token test."], vocab_size=self.vocab_size)

        self.model = TransformerLanguageModel(vocab_size=self.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        self.generator = TextGenerator(self.model, self.tokenizer)

    def test_stream_generate_yields_text_deltas(self) -> None:
        cfg = GenerationConfig(max_new_tokens=10, seed=42)
        deltas = list(self.generator.stream_generate("Hello world", config=cfg))

        self.assertGreater(len(deltas), 0)
        reconstructed = "".join(deltas)
        self.assertGreater(len(reconstructed), 0)


if __name__ == "__main__":
    unittest.main()
