"""
Comprehensive Integration Tests for NYSI Phase 16 Subsystems.
"""

import unittest
import numpy as np
from nysi.inference.generator import TextGenerator
from nysi.nn.attention_config import AttentionConfig
from nysi.nn.flash_attention import BlockwiseAttention
from nysi.nn.gqa import GroupedQueryAttention
from nysi.nn.mqa import MultiQueryAttention
from nysi.nn.language_model import TransformerLanguageModel
from nysi.reasoning.dataset import ReasoningFormat, ReasoningSFTDataset
from nysi.reasoning.quality import ReasoningQualityFilter
from nysi.reasoning.reasoning_tasks import SyntheticReasoningGenerator
from nysi.research.kv_cache_analysis import KVCacheAnalyzer
from nysi.tokenizer.bpe import BPETokenizer


class TestPhase16Integration(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab_size = 256
        cls.tokenizer = BPETokenizer(vocab_size=cls.vocab_size)
        cls.tokenizer.train(["Hello phase 16 integration corpus."], vocab_size=cls.vocab_size)
        cls.model = TransformerLanguageModel(vocab_size=cls.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        cls.generator = TextGenerator(cls.model, cls.tokenizer)

    def test_gqa_integration(self) -> None:
        cfg = AttentionConfig(d_model=16, num_query_heads=4, num_kv_heads=2)
        gqa = GroupedQueryAttention(cfg, seed=42)
        x = np.random.randn(1, 4, 16)
        out = gqa.forward(x)
        self.assertEqual(out.shape, (1, 4, 16))

    def test_mqa_integration(self) -> None:
        mqa = MultiQueryAttention(d_model=16, num_query_heads=4, seed=42)
        x = np.random.randn(1, 4, 16)
        out = mqa.forward(x)
        self.assertEqual(out.shape, (1, 4, 16))

    def test_blockwise_attention_integration(self) -> None:
        Q = np.random.randn(1, 2, 16, 8)
        K = np.random.randn(1, 2, 16, 8)
        V = np.random.randn(1, 2, 16, 8)

        ref_out = BlockwiseAttention.naive_attention(Q, K, V, causal=True)
        blk_out = BlockwiseAttention.blockwise_attention(Q, K, V, query_block_size=4, key_block_size=4, causal=True)
        err = np.max(np.abs(ref_out - blk_out))
        self.assertLess(err, 1e-5)

    def test_kv_cache_analysis_integration(self) -> None:
        res = KVCacheAnalyzer.analyze_memory(num_layers=4, seq_len=512, num_query_heads=8, head_dim=16)
        self.assertEqual(len(res), 3)
        self.assertGreater(res[1].reduction_ratio, 1.0)

    def test_reasoning_pipeline_integration(self) -> None:
        task = SyntheticReasoningGenerator.generate_task("multi_step", seed=42)
        self.assertTrue(ReasoningQualityFilter.validate_example(task))
        sft_data = ReasoningSFTDataset.convert_to_sft(task, format_type=ReasoningFormat.FORMAT_A)
        self.assertEqual(len(sft_data), 3)


if __name__ == "__main__":
    unittest.main()
