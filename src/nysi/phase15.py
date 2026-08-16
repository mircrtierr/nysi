"""
NYSI Phase 15 System Demonstration Entry Point
Run via: `python -m nysi.phase15 demo`
"""

import sys
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.research.audit import ArchitectureAuditor
from nysi.research.correctness import TransformerCorrectnessVerifier
from nysi.research.generation_eval import GenerationEvaluator
from nysi.research.reference_comparison import ReferenceArchitectureComparison
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.research.tokenizer_eval import TokenizerEvaluator
from nysi.research.training_benchmark import ControlledTrainingBenchmark
from nysi.tokenizer.bpe import BPETokenizer


def run_phase15_demo() -> None:
    """Executes full Phase 15 system demonstration matching prompt specification."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print(" NYSI Phase 15")
    print(" Architecture Validation & Research Benchmark")
    print("=" * 60)

    vocab_size = 256
    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(["NYSI research corpus for Phase 15 validation and benchmarking."], vocab_size=vocab_size)
    model = TransformerLanguageModel(vocab_size=vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42)
    generator = TextGenerator(model, tok)

    # 1. Architecture Audit
    audit = ArchitectureAuditor.audit_model(model, tok)
    print("\n[1] Architecture Audit")
    print(f"    Status                     : AUDITED")
    print(f"    Parameter Count            : {audit.transformer_blocks['total_parameters']:,}")
    print(f"    Vocab Size                 : {audit.tokenizer['vocab_size']}")

    # 2. Transformer Correctness
    corr = TransformerCorrectnessVerifier.verify_all()
    print("\n[2] Transformer Correctness")
    print(f"    Attention                  : {'PASS' if corr.attention_softmax_sum_pass else 'FAIL'}")
    print(f"    Causal Mask                : {'PASS' if corr.causal_masking_pass else 'FAIL'}")
    print(f"    Softmax                    : {'PASS' if corr.attention_softmax_sum_pass else 'FAIL'}")
    print(f"    KV Cache                   : {'PASS' if corr.kv_cache_equivalence_pass else 'FAIL'}")

    # 3. Reference Comparison
    ref_entries = ReferenceArchitectureComparison.get_comparison()
    print("\n[3] Reference Comparison")
    print(f"    Components Audited         : {len(ref_entries)}")
    for e in ref_entries[:3]:
        print(f"    - {e.component:26s} : [{e.status}] ({e.notes[:45]}...)")

    # 4. Architecture Experiments
    bench = ControlledTrainingBenchmark.run_benchmark_suite(tok)
    print("\n[4] Architecture Experiments")
    for r in bench:
        print(f"    - {r.exp_id:25s} : Loss {r.final_loss:.2f} | Val PPL {r.perplexity:.2f} | Decision: {r.decision}")

    # 5. Controlled Benchmark
    best_exp = min(bench, key=lambda x: x.val_loss)
    print("\n[5] Controlled Benchmark")
    print(f"    Best Validation Loss       : {best_exp.val_loss:.2f} ({best_exp.exp_id})")

    # 6. Reproducibility
    fp = ReproducibilityFramework.generate_fingerprint(seed=42)
    print("\n[6] Reproducibility")
    print(f"    Fingerprint                : {fp.source_hash}")

    # 7. Generation Evaluation
    gen_eval = GenerationEvaluator.evaluate_generation(generator, prompt="NYSI research")
    print("\n[7] Generation Evaluation")
    print(f"    Throughput                 : {gen_eval.tokens_per_second:.1f} tok/s")
    print(f"    1-Gram Repetition          : {gen_eval.one_gram_repetition_rate:.4f}")
    print(f"    Exact Reproducibility      : {'VERIFIED PASS' if gen_eval.deterministic_reproducible else 'FAIL'}")

    print("\n" + "=" * 60)
    print(" Phase 15 Demonstration Complete")
    print("=" * 60)


def main() -> None:
    run_phase15_demo()


if __name__ == "__main__":
    main()
