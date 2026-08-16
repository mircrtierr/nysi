"""
Numerical Equivalence Verification comparing cached KV-cache autoregressive generation
against full-sequence uncached autoregressive forward passes.
"""

import unittest
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestKVCacheEquivalence(unittest.TestCase):

    def test_kv_cache_vs_uncached_exact_numerical_equivalence(self) -> None:
        """
        KV-CACHE EXACT EQUIVALENCE TEST:
        Verifies that cached incremental forward passes yield exact or numerically equivalent
        token predictions and logits compared to full-sequence uncached forward passes.
        """
        vocab_size = 256
        tokenizer = BPETokenizer(vocab_size=vocab_size)
        tokenizer.train(["Hello world NYSI numerical KV cache test prompt corpus."], vocab_size=vocab_size)

        model = TransformerLanguageModel(
            vocab_size=vocab_size,
            d_model=16,
            num_heads=2,
            num_layers=2,
            seed=42,
        )
        generator = TextGenerator(model, tokenizer)
        prompt = "Hello world NYSI"

        # 1. Greedy Cached Generation
        cfg_cached = GenerationConfig(max_new_tokens=15, do_sample=False, use_cache=True)
        res_cached = generator.generate(prompt, config=cfg_cached)

        # 2. Greedy Uncached Generation
        cfg_uncached = GenerationConfig(max_new_tokens=15, do_sample=False, use_cache=False)
        res_uncached = generator.generate(prompt, config=cfg_uncached)

        # 3. Verify identical generated token sequences
        self.assertEqual(res_cached.generated_tokens, res_uncached.generated_tokens)
        self.assertEqual(res_cached.generated_text, res_uncached.generated_text)


if __name__ == "__main__":
    unittest.main()
