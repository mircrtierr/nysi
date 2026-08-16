"""
Unit tests for Phase 15 Research, Audit, Correctness, RoPE, RMSNorm, SwiGLU, and Reproducibility modules.
"""

import unittest
import numpy as np
from nysi.inference.generator import TextGenerator
from nysi.nn.feed_forward import SwiGLUFeedForwardNetwork
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.normalization import RMSNorm
from nysi.nn.positional import RotaryPositionalEmbedding
from nysi.research.ablation import AblationConfig, AblationRunner
from nysi.research.audit import ArchitectureAuditor
from nysi.research.correctness import TransformerCorrectnessVerifier
from nysi.research.generation_eval import GenerationEvaluator
from nysi.research.initialization_eval import InitializationEvaluator
from nysi.research.reference_comparison import ReferenceArchitectureComparison
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.research.tokenizer_eval import TokenizerEvaluator
from nysi.tokenizer.bpe import BPETokenizer


class TestPhase15Research(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab_size = 256
        cls.tokenizer = BPETokenizer(vocab_size=cls.vocab_size)
        cls.tokenizer.train(["Hello phase 15 research test corpus."], vocab_size=cls.vocab_size)
        cls.model = TransformerLanguageModel(vocab_size=cls.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        cls.generator = TextGenerator(cls.model, cls.tokenizer)

    def test_architecture_auditor(self) -> None:
        audit = ArchitectureAuditor.audit_model(self.model, self.tokenizer)
        self.assertEqual(audit.tokenizer["vocab_size"], self.vocab_size)
        self.assertEqual(audit.attention["num_heads"], 2)

    def test_reference_architecture_comparison(self) -> None:
        entries = ReferenceArchitectureComparison.get_comparison()
        self.assertGreater(len(entries), 5)
        self.assertTrue(any(e.component == "Token Embeddings" for e in entries))

    def test_transformer_correctness_verifier(self) -> None:
        report = TransformerCorrectnessVerifier.verify_all()
        self.assertTrue(report.attention_softmax_sum_pass)
        self.assertTrue(report.causal_masking_pass)
        self.assertTrue(report.cross_entropy_grad_pass)
        self.assertTrue(report.kv_cache_equivalence_pass)

    def test_tokenizer_evaluator(self) -> None:
        metrics = TokenizerEvaluator.evaluate(self.tokenizer)
        self.assertGreater(len(metrics), 3)
        self.assertGreater(metrics[0].bytes_per_token, 0.0)

    def test_rotary_positional_embedding_rope(self) -> None:
        rope = RotaryPositionalEmbedding(dim=16, max_len=100)
        x = np.random.randn(2, 4, 16)
        out = rope.forward(x)
        self.assertEqual(out.shape, x.shape)
        self.assertFalse(np.isnan(out).any())

    def test_rmsnorm(self) -> None:
        norm = RMSNorm(normalized_shape=16)
        x = np.random.randn(2, 4, 16)
        out = norm.forward(x)
        self.assertEqual(out.shape, x.shape)

        # Check RMS is approx 1
        rms_val = np.sqrt(np.mean(out ** 2, axis=-1))
        np.testing.assert_allclose(rms_val, 1.0, atol=1e-2)

    def test_swiglu_ffn(self) -> None:
        ffn = SwiGLUFeedForwardNetwork(d_model=16, seed=42)
        x = np.random.randn(2, 4, 16)
        out = ffn.forward(x)
        self.assertEqual(out.shape, x.shape)

    def test_initialization_evaluator(self) -> None:
        diag = InitializationEvaluator.evaluate_strategy("xavier")
        self.assertFalse(diag.has_nan_or_inf)

    def test_ablation_runner(self) -> None:
        cfg = AblationConfig(exp_id="TEST_001", position_type="rope", norm_type="rmsnorm")
        res = AblationRunner.run_experiment(cfg, self.tokenizer)
        self.assertEqual(res.exp_id, "TEST_001")
        self.assertIn(res.decision, ["ADOPT", "KEEP EXPERIMENTAL", "REJECT"])

    def test_reproducibility_framework(self) -> None:
        fp1 = ReproducibilityFramework.generate_fingerprint(seed=42)
        fp2 = ReproducibilityFramework.generate_fingerprint(seed=42)
        self.assertTrue(ReproducibilityFramework.verify_reproducibility(fp1, fp2))

    def test_generation_evaluator(self) -> None:
        m = GenerationEvaluator.evaluate_generation(self.generator, prompt="NYSI test")
        self.assertTrue(m.deterministic_reproducible)
        self.assertGreater(m.tokens_per_second, 0.0)


if __name__ == "__main__":
    unittest.main()
