"""
Unit tests for SpeculativeDecoder mathematically correct speculative sampling.
"""

import unittest
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.speculative import SpeculativeDecoder
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestSpeculative(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello speculative decoding test corpus."], vocab_size=self.vocab_size)

        # Target model (2 layers, d_model=32) and Draft model (1 layer, d_model=16)
        self.target_model = TransformerLanguageModel(
            vocab_size=self.vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42
        )
        self.draft_model = TransformerLanguageModel(
            vocab_size=self.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42
        )

        self.decoder = SpeculativeDecoder(
            target_model=self.target_model,
            draft_model=self.draft_model,
            tokenizer=self.tokenizer,
        )

    def test_speculative_generation_basic(self) -> None:
        cfg = GenerationConfig(max_new_tokens=10, do_sample=False, seed=42)
        res, metrics = self.decoder.generate_speculative("Hello", config=cfg, draft_length=3)

        self.assertGreater(res.generated_token_count, 0)
        self.assertGreater(metrics.total_draft_tokens_proposed, 0)
        self.assertIsInstance(metrics.acceptance_rate, float)

    def test_speculative_determinism(self) -> None:
        cfg = GenerationConfig(max_new_tokens=5, do_sample=True, temperature=0.7, seed=42)
        res1, _ = self.decoder.generate_speculative("Test", config=cfg, draft_length=2)
        res2, _ = self.decoder.generate_speculative("Test", config=cfg, draft_length=2)

        self.assertEqual(res1.generated_text, res2.generated_text)


if __name__ == "__main__":
    unittest.main()
