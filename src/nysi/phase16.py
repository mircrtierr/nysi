"""
NYSI Phase 16 System Demonstration Entry Point
Run via: `python -m nysi.phase16 demo`
"""

import sys
import numpy as np
from nysi.inference.generator import TextGenerator
from nysi.inference.kv_cache import KVCache
from nysi.nn.attention_config import AttentionConfig
from nysi.nn.flash_attention import BlockwiseAttention
from nysi.nn.gqa import GroupedQueryAttention
from nysi.nn.mqa import MultiQueryAttention
from nysi.nn.language_model import TransformerLanguageModel
from nysi.reasoning.dataset import ReasoningFormat, ReasoningSFTDataset
from nysi.reasoning.evaluation import ReasoningEvaluator
from nysi.reasoning.quality import ReasoningQualityFilter
from nysi.reasoning.reasoning_tasks import SyntheticReasoningGenerator
from nysi.research.attention_benchmark import AttentionBenchmark
from nysi.research.kv_cache_analysis import KVCacheAnalyzer
from nysi.research.phase16_benchmark import Phase16MasterBenchmark
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.tokenizer.bpe import BPETokenizer


def run_phase16_demo() -> None:
    """Executes full Phase 16 end-to-end demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print(" NYSI Phase 16: Efficient Attention & Reasoning Research Demo")
    print("=" * 70)

    vocab_size = 256
    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(["NYSI Phase 16 efficient attention and reasoning corpus."], vocab_size=vocab_size)
    model = TransformerLanguageModel(vocab_size=vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42)
    generator = TextGenerator(model, tok)

    # 1. GQA & MQA Architecture Verification
    print("\n--- DEMO 1: Grouped-Query (GQA) & Multi-Query (MQA) Attention ---")
    cfg_gqa = AttentionConfig(d_model=32, num_query_heads=8, num_kv_heads=2)
    gqa = GroupedQueryAttention(cfg_gqa, seed=42)
    mqa = MultiQueryAttention(d_model=32, num_query_heads=8, seed=42)

    print(f"  GQA Config (8Q, 2KV)        : Group Size = {gqa.group_size}, Params = {gqa.parameter_count()}")
    print(f"  MQA Config (8Q, 1KV)        : Group Size = {mqa.group_size}, Params = {mqa.parameter_count()}")
    print(f"  GQA Cache Memory (2k seq)   : {gqa.cache_memory_bytes(2048) / 1024.0:.2f} KB")

    # 2. KV Cache Memory Analysis
    print("\n--- DEMO 2: KV Cache Memory Reduction Analysis ---")
    kv_analysis = KVCacheAnalyzer.analyze_memory(num_layers=12, seq_len=2048, num_query_heads=16, head_dim=64)
    for m in kv_analysis:
        print(f"  [{m.variant_name:5s}] Mem: {m.memory_mb:6.2f} MB | Reduction: {m.percentage_reduction:5.1f}% | Ratio: {m.reduction_ratio}x")

    # 3. FlashAttention-Style Online Softmax Blockwise Attention
    print("\n--- DEMO 3: Blockwise Attention vs Naive Verification ---")
    Q = np.random.randn(1, 2, 64, 32)
    K = np.random.randn(1, 2, 64, 32)
    V = np.random.randn(1, 2, 64, 32)

    ref_out = BlockwiseAttention.naive_attention(Q, K, V, causal=True)
    blk_out = BlockwiseAttention.blockwise_attention(Q, K, V, query_block_size=16, key_block_size=16, causal=True)
    max_err = float(np.max(np.abs(ref_out - blk_out)))

    print(f"  Blockwise Attention Error   : {max_err:.2e} (Threshold < 1e-5)")
    print(f"  Equivalence Verdict         : {'VERIFIED PASS (< 1e-5)' if max_err < 1e-5 else 'FAIL'}")

    # 4. Synthetic Reasoning Data & Quality Control
    print("\n--- DEMO 4: Synthetic Reasoning Task & Quality Filter ---")
    task_ex = SyntheticReasoningGenerator.generate_task("multi_step", seed=42)
    is_valid = ReasoningQualityFilter.validate_example(task_ex)
    print(f"  Problem                     : {task_ex.problem}")
    print(f"  Reasoning Steps             : {task_ex.reasoning_steps}")
    print(f"  Final Answer                : {task_ex.final_answer}")
    print(f"  Quality Filter Validation   : {'PASSED' if is_valid else 'FAILED'}")

    # 5. Reasoning SFT Format Conversion
    print("\n--- DEMO 5: Reasoning SFT Dataset Format ---")
    sft_msgs = ReasoningSFTDataset.convert_to_sft(task_ex, format_type=ReasoningFormat.FORMAT_A)
    print(f"  Converted Messages Count    : {len(sft_msgs)}")
    print(f"  System Message              : {sft_msgs[0].content}")
    print(f"  Assistant Response          : {sft_msgs[2].content[:60]}...")

    # 6. Reproducibility Fingerprint
    print("\n--- DEMO 6: Master Benchmarking & Reproducibility ---")
    fp = ReproducibilityFramework.generate_fingerprint(seed=42)
    print(f"  Experiment Fingerprint      : {fp.source_hash}")

    print("\n" + "=" * 70)
    print(" End-to-End Phase 16 System Demonstration Complete!")
    print("=" * 70)


def main() -> None:
    run_phase16_demo()


if __name__ == "__main__":
    main()
