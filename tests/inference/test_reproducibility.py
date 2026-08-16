"""
Strict Reproducibility Tests verifying identical generation token sequences under identical seeds.
"""

import unittest
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestReproducibility(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello world reproducibility test corpus."], vocab_size=self.vocab_size)

        self.model = TransformerLanguageModel(
            vocab_size=self.vocab_size,
            d_model=16,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        self.generator = TextGenerator(self.model, self.tokenizer)
        self.prompt = "Hello world"

    def test_greedy_decoding_reproducibility(self) -> None:
        cfg = GenerationConfig(max_new_tokens=15, do_sample=False)
        res1 = self.generator.generate(self.prompt, config=cfg)
        res2 = self.generator.generate(self.prompt, config=cfg)
        self.assertEqual(res1.generated_tokens, res2.generated_tokens)

    def test_temperature_sampling_reproducibility(self) -> None:
        cfg1 = GenerationConfig(max_new_tokens=15, temperature=0.8, seed=12345)
        cfg2 = GenerationConfig(max_new_tokens=15, temperature=0.8, seed=12345)
        res1 = self.generator.generate(self.prompt, config=cfg1)
        res2 = self.generator.generate(self.prompt, config=cfg2)
        self.assertEqual(res1.generated_tokens, res2.generated_tokens)

    def test_top_k_sampling_reproducibility(self) -> None:
        cfg1 = GenerationConfig(max_new_tokens=15, top_k=10, seed=999)
        cfg2 = GenerationConfig(max_new_tokens=15, top_k=10, seed=999)
        res1 = self.generator.generate(self.prompt, config=cfg1)
        res2 = self.generator.generate(self.prompt, config=cfg2)
        self.assertEqual(res1.generated_tokens, res2.generated_tokens)

    def test_top_p_sampling_reproducibility(self) -> None:
        cfg1 = GenerationConfig(max_new_tokens=15, top_p=0.85, seed=777)
        cfg2 = GenerationConfig(max_new_tokens=15, top_p=0.85, seed=777)
        res1 = self.generator.generate(self.prompt, config=cfg1)
        res2 = self.generator.generate(self.prompt, config=cfg2)
        self.assertEqual(res1.generated_tokens, res2.generated_tokens)


if __name__ == "__main__":
    unittest.main()
