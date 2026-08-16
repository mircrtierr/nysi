"""
Research CLI Entry Point with Phase 16 and Phase 17 Extensions.
Run via: `python -m nysi.research [gqa | mqa | kv-cache | flash-attention | reasoning-generate | moe | cache | alignment | dpo | ppo | phase17 | demo]`
"""

import sys
from nysi.inference.generator import TextGenerator
from nysi.nn.attention_config import AttentionConfig
from nysi.nn.gqa import GroupedQueryAttention
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.reasoning.reasoning_tasks import SyntheticReasoningGenerator
from nysi.research.alignment_benchmark import AlignmentBenchmark
from nysi.research.attention_benchmark import AttentionBenchmark
from nysi.research.kv_cache_analysis import KVCacheAnalyzer
from nysi.research.moe_benchmark import MoEBenchmark
from nysi.research.paged_cache_benchmark import PagedKVBenchmark
from nysi.research.phase17_benchmark import Phase17MasterBenchmark
from nysi.tokenizer.bpe import BPETokenizer


def main() -> None:
    args = sys.argv[1:]
    cmd = args[0] if args else "phase17"

    vocab_size = 256
    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(["NYSI research corpus text"], vocab_size=vocab_size)

    if cmd in ("gqa", "mqa"):
        cfg = AttentionConfig(d_model=32, num_query_heads=8, num_kv_heads=2 if cmd == "gqa" else 1)
        gqa = GroupedQueryAttention(cfg, seed=42)
        print(f"=== NYSI {cmd.upper()} Attention Module ===")
        print(f"  Query Heads   : {gqa.num_query_heads}")
        print(f"  KV Heads      : {gqa.num_kv_heads}")
        print(f"  Group Size    : {gqa.group_size}")
        print(f"  Params        : {gqa.parameter_count()}")

    elif cmd in ("kv-cache", "benchmark-kv"):
        print(KVCacheAnalyzer.to_json())

    elif cmd in ("flash-attention", "benchmark-attention", "attention"):
        print(AttentionBenchmark.to_json())

    elif cmd in ("moe", "benchmark-moe"):
        print(MoEBenchmark.to_json())

    elif cmd in ("cache", "paged-cache", "benchmark-paged-cache"):
        print(PagedKVBenchmark.to_json())

    elif cmd in ("alignment", "dpo", "ppo", "benchmark-alignment"):
        print(AlignmentBenchmark.to_json())

    elif cmd in ("phase17", "demo", "all"):
        from nysi.phase17 import run_phase17_demo
        run_phase17_demo()

    else:
        print(f"Unknown command '{cmd}'. Available: moe, cache, alignment, dpo, ppo, gqa, mqa, flash-attention, phase17")


if __name__ == "__main__":
    main()
