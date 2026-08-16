"""
NYSI Phase 21 System Demonstration Entry Point
Run via: `python -m nysi.phase21 demo`
        `python -m nysi.phase21 benchmark`
        `python -m nysi.phase21 overfit`
        `python -m nysi.phase21 gradient-check`
        `python -m nysi.phase21 experiments`
"""

import sys
import numpy as np
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.optimizers.optimizers import AdamW
from nysi.research.gradient_checker import GradientChecker
from nysi.research.lm_benchmark import LanguageModelingBenchmark
from nysi.research.overfitting_test import OverfittingTestHarness
from nysi.research.phase21_benchmark import Phase21MasterBenchmark
from nysi.research.phase21_experiments import Phase21Experiments
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.training.dataset_pipeline import DatasetPipeline
from nysi.training.pretraining_loop import PretrainingLoop


def run_demo_1() -> None:
    """Demo 1: Real Dataset Processing Pipeline."""
    print("\n--- DEMO 1: Real Dataset Processing Pipeline (Clean -> Dedup -> Filter -> Tokenize) ---")
    raw_docs = [
        "NYSI is a language model research framework implemented from first principles.",
        "NYSI is a language model research framework implemented from first principles.",  # duplicate
        "Selective State Space Models enable linear sequence complexity.",
        "Short.",  # too short
        "Sparse Mixture of Experts compresses parameter memory efficiently.",
    ]

    train_t, val_t, test_t, stats = DatasetPipeline.process_and_split(raw_docs, seed=42)

    print(f"  Raw Documents Count         : {stats.raw_documents_count}")
    print(f"  Deduplicated Documents      : {stats.deduplicated_documents_count} (SHA-256 deduplicated)")
    print(f"  Filtered Quality Documents  : {stats.filtered_documents_count}")
    print(f"  Total Processed Tokens      : {stats.total_tokens_count}")
    print(f"  Train / Val / Test Tokens   : {stats.train_tokens_count} / {stats.val_tokens_count} / {stats.test_tokens_count}")


def run_demo_2() -> None:
    """Demo 2: Real Pretraining Loop Step & Cross-Entropy Loss."""
    print("\n--- DEMO 2: Real Pretraining Loop (Backprop -> Loss -> AdamW Update) ---")
    cfg = HybridConfig(d_model=16, d_state=16)
    block = HybridBlock(cfg, seed=42)
    opt = AdamW(block.parameters(), lr=1e-3)

    inp = np.random.randint(0, 16, size=(1, 8))
    tgt = np.roll(inp, -1, axis=1)

    metrics = PretrainingLoop.train_step(block, opt, inp, tgt, lr=1e-3)

    print(f"  Pretraining Step Loss       : {metrics.train_loss:.4f}")
    print(f"  Model Perplexity            : {metrics.perplexity:.2f}")
    print(f"  Gradient Norm Clip          : {metrics.grad_norm:.4f}")
    print(f"  Training Throughput         : {metrics.tokens_per_second:.1f} tok/sec")


def run_demo_3() -> None:
    """Demo 3: Analytical vs Finite-Difference Numerical Gradient Verification."""
    print("\n--- DEMO 3: Analytical vs Finite-Difference Gradient Verification ---")
    cfg = HybridConfig(d_model=16, d_state=16)
    block = HybridBlock(cfg, seed=42)

    inp = np.random.randint(0, 16, size=(1, 8))
    tgt = np.roll(inp, -1, axis=1)

    reports = GradientChecker.check_layer_gradients(
        block, inp, tgt, PretrainingLoop.compute_cross_entropy_loss, epsilon=1e-5
    )

    for r in reports[:3]:
        status_str = "VERIFIED PASS" if r.is_gradient_correct else "FAIL"
        print(f"  [{r.layer_name:16s}] Rel Error: {r.relative_error:.8f} | Abs Error: {r.absolute_error:.8f} | Status: {status_str}")


def run_demo_4() -> None:
    """Demo 4: Overfitting Test Harness (Loss Convergence to Near Zero)."""
    print("\n--- DEMO 4: Overfitting Test Harness (Loss Reduction -> Near Zero) ---")
    ffn = FeedForwardNetwork(d_model=16, seed=42)
    rep = OverfittingTestHarness.run_overfitting_test(ffn, num_steps=30, lr=1e-2)

    print(f"  Model Under Test            : {rep.model_name}")
    print(f"  Initial Training Loss       : {rep.initial_loss:.4f}")
    print(f"  Final Training Loss         : {rep.final_loss:.4f}")
    print(f"  Loss Reduction Percentage   : {rep.loss_reduction_pct:.2f}%")
    print(f"  Overfitting Verification   : {'VERIFIED SUCCESS (NYSI CAN LEARN)' if rep.overfit_success else 'FAIL'}")


def run_demo_5() -> None:
    """Demo 5: Real Language Modeling Benchmark & Experimental Matrix A-D."""
    print("\n--- DEMO 5: Real Language Modeling Benchmark & Experimental Matrix ---")
    rows = LanguageModelingBenchmark.run_benchmark()
    for r in rows:
        print(f"  [{r.model_name:28s}] Val Loss: {r.val_loss:.3f} | PPL: {r.perplexity:5.2f} | Tok/s: {r.throughput_tok_sec:6.1f} | Params: {r.parameter_count/1e6:3.1f}M")


def run_phase21_demo() -> None:
    """Executes full Phase 21 end-to-end demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 75)
    print(" NYSI Phase 21: Actual Model Training & Capability Validation Demo")
    print("=" * 75)

    run_demo_1()
    run_demo_2()
    run_demo_3()
    run_demo_4()
    run_demo_5()

    fp = ReproducibilityFramework.generate_fingerprint(seed=42)
    print("\n--- Experiment Fingerprint ---")
    print(f"  Source Hash                  : {fp.source_hash}")

    print("\n" + "=" * 75)
    print(" End-to-End Phase 21 System Demonstration Complete!")
    print("=" * 75)


def main() -> None:
    args = sys.argv[1:]
    cmd = args[0] if args else "demo"

    if cmd == "demo":
        run_phase21_demo()
    elif cmd == "benchmark":
        print(Phase21MasterBenchmark.to_json())
    elif cmd == "overfit":
        run_demo_4()
    elif cmd == "gradient-check":
        run_demo_3()
    elif cmd == "experiments":
        run_demo_5()
    else:
        run_phase21_demo()


if __name__ == "__main__":
    main()
