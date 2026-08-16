"""
NYSI Phase 20 System Demonstration Entry Point
Run via: `python -m nysi.phase20 demo`
        `python -m nysi.phase20 benchmark`
        `python -m nysi.phase20 inspect-hybrid`
        `python -m nysi.phase20 inspect-moe`
        `python -m nysi.phase20 inspect-rlaif`
"""

import sys
import numpy as np
from nysi.alignment.improvement import SelfImprovementManager
from nysi.alignment.rlaif_dataset import RLAIFPreferenceGenerator
from nysi.alignment.self_play import SelfPlayGenerator
from nysi.nn.expert_packer import ExpertPacker
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.hybrid_moe import HybridMoE
from nysi.nn.hybrid_stack import HybridStack
from nysi.nn.merge_gate import MergeGate
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.research.hybrid_benchmark import HybridBenchmark
from nysi.research.hybrid_correctness import HybridCorrectnessVerifier
from nysi.research.hybrid_moe_analysis import HybridMoEMemoryAnalyzer
from nysi.research.phase20_benchmark import Phase20MasterBenchmark
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.research.rlaif_iteration import RLAIFIterationBenchmark


def run_demo_1() -> None:
    """Demo 1: Hybrid Transformer + Selective SSM Block & MergeGate."""
    print("\n--- DEMO 1: Hybrid Block (Attention + Selective SSM + MergeGate) ---")
    cfg = HybridConfig(d_model=16, d_state=16, merge_strategy="learned_gate")
    block = HybridBlock(cfg, seed=42)

    x = np.random.randn(1, 8, 16)
    out = block.forward(x)

    gate_vals = block.merge_gate.last_gate_values
    rep = HybridCorrectnessVerifier.verify_all(block, seq_len=8)

    print(f"  Hybrid Block Output Shape    : {out.shape}")
    print(f"  Learned Gate Mean Value      : {np.mean(gate_vals):.4f} (Attention vs SSM weight)")
    print(f"  Residual Correctness         : {'VERIFIED PASS' if rep.residual_correctness else 'FAIL'}")
    print(f"  Gate Bounds [0, 1] Valid     : {'VERIFIED PASS' if rep.gate_bounds_valid else 'FAIL'}")
    print(f"  Strict Causality Check       : {'VERIFIED PASS' if rep.causality_valid else 'FAIL'}")


def run_demo_2() -> None:
    """Demo 2: Quantized MoE + SSM Integration & Expert Packer."""
    print("\n--- DEMO 2: Quantized Sparse MoE + SSM Integration & Expert Packer ---")
    cfg_moe = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
    moe = SparseMoELayer(cfg_moe, seed=42)
    x = np.random.randn(1, 4, 16)

    packed_exp = ExpertPacker.pack_expert(moe.experts[0], bit_width=8)
    h_moe_int8 = HybridMoE(moe, bit_width=8)
    h_moe_int4 = HybridMoE(moe, bit_width=4)

    reports = HybridMoEMemoryAnalyzer.analyze_hybrid_moe(moe, x)

    print(f"  Single Expert FP32 Memory    : {moe.experts[0].parameter_count() * 8} bytes")
    print(f"  Packed INT8 Expert Memory    : {packed_exp.memory_bytes()} bytes")
    for r in reports:
        print(f"  [{r.precision_mode:26s}] Total Memory: {r.total_packed_memory_bytes:5d} B | Active: {r.active_memory_per_token_bytes:4d} B | Ratio: {r.compression_ratio_measured:4.2f}x ({r.category})")


def run_demo_3() -> None:
    """Demo 3: Self-Improvement Iterative RLAIF Framework."""
    print("\n--- DEMO 3: Self-Improvement RLAIF Loop & Dataset Expansion ---")
    prompts = [
        "Explain quantum computing step by step",
        "Write a Python function for binary search",
    ]

    mgr = SelfImprovementManager(max_iterations=2, seed=42)
    rep1 = mgr.execute_iteration(prompts)
    rep2 = mgr.execute_iteration(prompts)

    print(f"  Iteration 1 Accepted Pairs   : {rep1.accepted_samples} / {rep1.prompts_evaluated} (Dataset Size: {rep1.total_dataset_size})")
    print(f"  Iteration 2 Accepted Pairs   : {rep2.accepted_samples} / {rep2.prompts_evaluated} (Dataset Size: {rep2.total_dataset_size})")
    print(f"  Iteration 2 Fingerprint     : {rep2.fingerprint}")


def run_phase20_demo() -> None:
    """Executes full Phase 20 end-to-end demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 75)
    print(" NYSI Phase 20: Hybrid Transformer-SSM, Quantized MoE & RLAIF Demo")
    print("=" * 75)

    run_demo_1()
    run_demo_2()
    run_demo_3()

    fp = ReproducibilityFramework.generate_fingerprint(seed=42)
    print("\n--- Experiment Fingerprint ---")
    print(f"  Source Hash                  : {fp.source_hash}")

    print("\n" + "=" * 75)
    print(" End-to-End Phase 20 System Demonstration Complete!")
    print("=" * 75)


def main() -> None:
    args = sys.argv[1:]
    cmd = args[0] if args else "demo"

    if cmd == "demo":
        run_phase20_demo()
    elif cmd == "benchmark":
        print(Phase20MasterBenchmark.to_json())
    elif cmd == "inspect-hybrid":
        run_demo_1()
    elif cmd == "inspect-moe":
        run_demo_2()
    elif cmd == "inspect-rlaif":
        run_demo_3()
    else:
        run_phase20_demo()


if __name__ == "__main__":
    main()
