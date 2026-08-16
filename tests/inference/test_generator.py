"""
Unit tests for TextGenerator autoregressive generation engine.
"""

import unittest
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestGenerator(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello world NYSI generator test corpus."], vocab_size=self.vocab_size)

        self.model = TransformerLanguageModel(
            vocab_size=self.vocab_size,
            d_model=16,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        self.generator = TextGenerator(self.model, self.tokenizer)

    def test_generate_string_prompt(self) -> None:
        cfg = GenerationConfig(max_new_tokens=10, seed=42)
        res = self.generator.generate("Hello world", config=cfg)

        self.assertEqual(res.prompt_text, "Hello world")
        self.assertEqual(len(res.generated_tokens), 10)
        self.assertGreater(res.tokens_per_second, 0.0)
        self.assertIn(res.finish_reason, ("max_new_tokens", "eos", "context_limit"))

    def test_generate_tokens_direct(self) -> None:
        cfg = GenerationConfig(max_new_tokens=5, seed=42)
        tokens = [1, 2, 3, 4]
        res = self.generator.generate_tokens(tokens, config=cfg)

        self.assertEqual(res.prompt_tokens, tokens)
        self.assertEqual(len(res.generated_tokens), 5)

    def test_eos_stopping_condition(self) -> None:
        # Set eos_token_id to first generated token to force EOS stop
        cfg_test = GenerationConfig(max_new_tokens=10, seed=42)
        res_test = self.generator.generate("Hello", config=cfg_test)
        eos_id = res_test.generated_tokens[0]

        cfg_eos = GenerationConfig(max_new_tokens=10, eos_token_id=eos_id, min_new_tokens=1, seed=42)
        res_eos = self.generator.generate("Hello", config=cfg_eos)

        self.assertEqual(res_eos.finish_reason, "eos")
        self.assertEqual(len(res_eos.generated_tokens), 1)


if __name__ == "__main__":
    unittest.main()
