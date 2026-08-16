"""
Unit tests for GenerationMetrics and evaluate_generation_dataset.
"""

import unittest
from nysi.inference.evaluation import GenerationMetrics, evaluate_generation_dataset
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestGenerationMetrics(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello world generation metrics evaluation dataset."], vocab_size=self.vocab_size)

        self.model = TransformerLanguageModel(vocab_size=self.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        self.generator = TextGenerator(self.model, self.tokenizer)

    def test_evaluate_generation_dataset(self) -> None:
        prompts = ["Hello world", "NYSI test"]
        cfg = GenerationConfig(max_new_tokens=8, seed=42)

        metrics = evaluate_generation_dataset(self.generator, prompts, config=cfg)
        self.assertEqual(metrics.total_prompts, 2)
        self.assertGreater(metrics.total_generated_tokens, 0)
        self.assertGreater(metrics.tokens_per_second, 0.0)
        self.assertGreaterEqual(metrics.repetition_rate, 0.0)
        self.assertGreaterEqual(metrics.unique_token_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
