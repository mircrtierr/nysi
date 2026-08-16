"""
Comprehensive Unit & Integration Tests for InferenceEngine.
"""

import os
import shutil
import tempfile
import unittest
import numpy as np

from nysi.inference.engine import InferenceEngine
from nysi.inference.generation import GenerationConfig
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer import BPETokenizer
from nysi.training.checkpoint import load_checkpoint, save_checkpoint


class TestInferenceEngine(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)
        self.corpus = "Hello NYSI deep learning transformer language model architecture!"
        self.tokenizer = BPETokenizer(vocab_size=100)
        self.tokenizer.train(self.corpus)

        self.model = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=16,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            max_len=128,
            seed=42,
        )

        self.engine = InferenceEngine(self.model, self.tokenizer)
        self.prompt = "Hello NYSI"

    def test_greedy_generation_determinism(self) -> None:
        g1 = self.engine.generate_greedy(self.prompt, max_new_tokens=10, use_cache=True)
        g2 = self.engine.generate_greedy(self.prompt, max_new_tokens=10, use_cache=True)
        self.assertEqual(g1, g2)

    def test_seed_reproducibility(self) -> None:
        c1 = GenerationConfig(max_new_tokens=10, temperature=0.8, top_k=20, seed=42)
        c2 = GenerationConfig(max_new_tokens=10, temperature=0.8, top_k=20, seed=42)
        r1 = self.engine.generate(self.prompt, config=c1)
        r2 = self.engine.generate(self.prompt, config=c2)

        self.assertEqual(r1.generated_tokens, r2.generated_tokens)
        self.assertEqual(r1.generated_text, r2.generated_text)

    def test_cached_vs_uncached_generation_equivalence(self) -> None:
        """
        CRITICAL CACHED VS UNCACHED EQUIVALENCE TEST:
        Verifies that KV-cached autoregressive generation produces token IDs
        exactly identical to full-sequence uncached recomputation.
        """
        c_uncached = GenerationConfig(max_new_tokens=8, do_sample=False, use_cache=False)
        c_cached = GenerationConfig(max_new_tokens=8, do_sample=False, use_cache=True)

        r_uncached = self.engine.generate(self.prompt, config=c_uncached)
        r_cached = self.engine.generate(self.prompt, config=c_cached)

        self.assertEqual(r_cached.generated_tokens, r_uncached.generated_tokens)
        self.assertEqual(r_cached.generated_text, r_uncached.generated_text)

    def test_max_new_tokens_constraint(self) -> None:
        res = self.engine.generate(self.prompt, max_new_tokens=12, do_sample=False)
        self.assertEqual(len(res.generated_tokens), 12)

    def test_eos_stopping_condition(self) -> None:
        eos_id = res_first_token = self.engine.generate(self.prompt, max_new_tokens=1, do_sample=False).generated_tokens[0]

        config = GenerationConfig(
            max_new_tokens=20,
            min_new_tokens=1,
            do_sample=False,
            eos_token_id=eos_id,
        )
        res = self.engine.generate(self.prompt, config=config)
        self.assertEqual(res.finished_reason, "eos")
        self.assertLessEqual(len(res.generated_tokens), 20)

    def test_empty_prompt_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.generate("")

    def test_tokenizer_decode_contains_prompt(self) -> None:
        res = self.engine.generate(self.prompt, max_new_tokens=5, do_sample=False)
        self.assertTrue(res.generated_text.startswith("Hello NYSI"))

    def test_trained_checkpoint_loading_integration(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            ckpt_path = os.path.join(temp_dir, "model.pkl")
            save_checkpoint(ckpt_path, self.model, optimizer=None, step=10)

            fresh_model = TransformerLanguageModel(
                vocab_size=len(self.tokenizer.vocab),
                d_model=16,
                num_heads=4,
                num_layers=2,
                seed=99,
            )
            load_checkpoint(ckpt_path, fresh_model)

            fresh_engine = InferenceEngine(fresh_model, self.tokenizer)
            text = fresh_engine.generate_greedy(self.prompt, max_new_tokens=5)

            self.assertTrue(text.startswith("Hello NYSI"))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
