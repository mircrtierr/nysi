"""
NYSI Phase 19 System Demonstration Entry Point
Run via: `python -m nysi.phase19 demo`
"""

import sys
import numpy as np
from nysi.alignment.ai_feedback import AIFeedbackGenerator
from nysi.alignment.rlaif_dataset import RLAIFPreferenceGenerator
from nysi.alignment.rlaif_quality import RLAIFQualityFilter
from nysi.nn.expert_quantization import SymmetricQuantizer
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.quantized_moe import QuantizedMoE
from nysi.nn.rwkv_inspired import RWKVInspiredRecurrence
from nysi.nn.selective_ssm import SelectiveStateSpace
from nysi.nn.ssm_config import StateSpaceConfig
from nysi.nn.state_space import StateSpaceModel
from nysi.research.architecture_alternatives import ArchitectureAlternativesComparison
from nysi.research.moe_quantization_analysis import MoEQuantizationAnalyzer
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.research.rlaif_benchmark import RLAIFBenchmark
from nysi.research.ssm_correctness import SSMCorrectnessVerifier


def run_phase19_demo() -> None:
    """Executes full Phase 19 end-to-end demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 75)
    print(" NYSI Phase 19: Selective SSM, Quantized MoE & RLAIF Infrastructure Demo")
    print("=" * 75)

    # 1. Discrete State Space Model & Causality Verification
    print("\n--- DEMO 1: Discrete State Space Model (SSM) & Causality Verification ---")
    cfg_ssm = StateSpaceConfig(d_model=16, d_state=16, d_in=16, d_out=16)
    ssm = StateSpaceModel(cfg_ssm, seed=42)
    rep_ssm = SSMCorrectnessVerifier.verify_all(ssm, seq_len=32)

    print(f"  Step vs Sequence Equivalence  : {'VERIFIED PASS' if rep_ssm.step_sequence_equivalence else 'FAIL'}")
    print(f"  Hidden State Reset Valid      : {'VERIFIED PASS' if rep_ssm.reset_state_valid else 'FAIL'}")
    print(f"  Strict Causality Check        : {'VERIFIED PASS' if rep_ssm.causality_valid else 'FAIL'}")
    print(f"  Finite Output Validation      : {'VERIFIED PASS' if rep_ssm.finite_output_valid else 'FAIL'}")
    print(f"  Max Step-Sequence Diff        : {rep_ssm.max_step_seq_diff:.10f}")

    # 2. Mamba-Inspired Selective SSM & RWKV Recurrence
    print("\n--- DEMO 2: Mamba-Inspired Selective SSM & RWKV Recurrent Attention ---")
    mamba = SelectiveStateSpace(cfg_ssm, seed=42)
    rwkv = RWKVInspiredRecurrence(cfg_ssm, seed=42)

    u_seq = np.random.randn(1, 16, 16)
    y_mamba = mamba.forward(u_seq)
    y_rwkv = rwkv.forward(u_seq)

    print(f"  Selective SSM (Mamba) Shape   : {y_mamba.shape}")
    print(f"  RWKV Recurrence Output Shape  : {y_rwkv.shape}")
    print(f"  RWKV Inference Step Complexity : O(1) Constant Memory State Accumulation")

    # 3. Quantized MoE Expert Packing (INT8 vs INT4 Memory Compression)
    print("\n--- DEMO 3: Quantized MoE Expert Packing (INT8 / INT4 Compression) ---")
    cfg_moe = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
    moe = SparseMoELayer(cfg_moe, seed=42)
    q_reports = MoEQuantizationAnalyzer.analyze_moe(moe, u_seq[:, :4, :])

    for r in q_reports:
        print(f"  [{r.precision:14s}] Memory: {r.parameter_memory_bytes:5d} bytes | Compression: {r.compression_ratio:4.2f}x | SNR: {r.snr_db:.2f} dB")

    # 4. AI Feedback Generator & RLAIF Preference Pair Generation
    print("\n--- DEMO 4: AI Feedback Generator & Pairwise RLAIF Preference Pairing ---")
    prompt = "Explain quantum computing step by step"
    resp_a = "Quantum computing uses qubits and superposition to process information in parallel step by step."
    resp_b = "It uses computers."

    pair = RLAIFPreferenceGenerator.generate_pair(prompt, resp_a, resp_b, seed=42)
    if pair:
        print(f"  Prompt                       : '{pair.prompt}'")
        print(f"  Chosen Candidate             : '{pair.chosen[:60]}...'")
        print(f"  Rejected Candidate           : '{pair.rejected}'")
        print(f"  Preference Margin            : +{pair.preference_margin:.4f} ({pair.reason})")

    valid_pairs, q_rep = RLAIFQualityFilter.filter_pairs([pair] if pair else [])
    print(f"  RLAIF Data Quality Status    : {q_rep.quality_status} ({q_rep.passed_pairs} / {q_rep.total_pairs} pairs passed)")

    # 5. Architecture Alternatives Comparison Matrix & Fingerprint
    print("\n--- DEMO 5: Architecture Alternatives Comparison & Fingerprint ---")
    arch_rows = ArchitectureAlternativesComparison.evaluate_all()
    for row in arch_rows[:3]:
        print(f"  [{row.architecture_name:30s}] Attn: {row.attention_complexity:15s} | Step: {row.inference_step_complexity}")

    fp = ReproducibilityFramework.generate_fingerprint(seed=42)
    print(f"  Experiment Fingerprint       : {fp.source_hash}")

    print("\n" + "=" * 75)
    print(" End-to-End Phase 19 System Demonstration Complete!")
    print("=" * 75)


def main() -> None:
    run_phase19_demo()


if __name__ == "__main__":
    main()
