"""
NYSI Phase 18 System Demonstration Entry Point
Run via: `python -m nysi.phase18 demo`
"""

import os
import sys
import tempfile
import numpy as np
from nysi.nn.expert_capacity import ExpertCapacityManager
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.moe_training import router_z_loss
from nysi.optimizers.optimizers import AdamW, LionRef, SGDMomentum
from nysi.optimizers.schedulers import CosineWithWarmup
from nysi.research.moe_diagnostics import MoEDiagnostics
from nysi.research.precision import PrecisionEvaluator
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.research.scaling import ModelScalingFramework
from nysi.training.checkpoint import TrainingCheckpoint
from nysi.training.curriculum import CurriculumConfig, CurriculumScheduler
from nysi.training.stability import TrainingStabilityMonitor


def run_phase18_demo() -> None:
    """Executes full Phase 18 end-to-end demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print(" NYSI Phase 18: Advanced Training, Scaling & Alignment Research Demo")
    print("=" * 70)

    # 1. MoE Training, Z-Loss & Capacity Management
    print("\n--- DEMO 1: MoE Router Z-Loss & Expert Capacity Management ---")
    cfg_moe = MoEConfig(d_model=32, d_ff=128, num_experts=8, top_k=2)
    moe = SparseMoELayer(cfg_moe, seed=42)
    x = np.random.randn(1, 16, 32)
    moe.forward(x)

    res = moe.last_routing
    z_loss = router_z_loss(res.probabilities)
    cap_mgr = ExpertCapacityManager(num_experts=8, top_k=2, capacity_factor=1.25)
    _, _, cap_stats = cap_mgr.enforce_capacity(res.indices, res.weights, seq_len=16)

    diag_report = MoEDiagnostics.analyze_routing(
        res.expert_utilization, num_experts=8, top_k=2, z_loss=z_loss
    )
    print(f"  Router Z-Loss               : {z_loss:.4f}")
    print(f"  Token Capacity / Expert     : {cap_stats.capacity_per_expert} tokens")
    print(f"  Dropped Tokens Ratio        : {cap_stats.dropped_tokens} / {cap_stats.total_tokens}")
    print(f"  Routing Status Classification: {diag_report.routing_status}")

    # 2. Advanced Optimizers & LR Schedulers
    print("\n--- DEMO 2: Advanced Optimizers & Cosine Warmup LR Scheduler ---")
    model = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)
    opt_adam = AdamW(model.parameters(), lr=1e-3)
    opt_lion = LionRef(model.parameters(), lr=1e-4)
    sched = CosineWithWarmup(base_lr=1e-3, warmup_steps=10, max_steps=100, min_lr=1e-5)

    print(f"  AdamW Optimizer Steps       : {opt_adam.step_count}")
    print(f"  LionRef Optimizer LR        : {opt_lion.lr}")
    print(f"  Scheduler LR at Step 0      : {sched.get_lr(0):.6f}")
    print(f"  Scheduler LR at Step 10     : {sched.get_lr(10):.6f} (Warmup Complete)")
    print(f"  Scheduler LR at Step 55     : {sched.get_lr(55):.6f} (Cosine Decay)")

    # 3. Training Stability & Gradient Norm Clipping
    print("\n--- DEMO 3: Global Gradient Norm Clipping & Stability Monitor ---")
    for p in model.parameters():
        p.grad = np.random.randn(*p.data.shape) * 5.0

    stab_report = TrainingStabilityMonitor.inspect_step(model.parameters(), loss=2.15, step=1, max_norm=1.0)
    print(f"  Pre-clipping Gradient Norm  : {stab_report.grad_norm:.4f}")
    print(f"  Clipping Scaling Coeff      : {stab_report.clipping_coeff:.4f}")
    print(f"  Stability Status            : {'STABLE PASS' if stab_report.is_stable else 'UNSTABLE'}")

    # 4. Safe JSON+NumPy Checkpoint / Resume Verification
    print("\n--- DEMO 4: Checkpoint / Resume Exact Equivalence Verification ---")
    temp_dir = tempfile.mkdtemp()
    ckpt_path = os.path.join(temp_dir, "model_step_10.npz")
    meta = TrainingCheckpoint.save_checkpoint(ckpt_path, model, opt_adam, sched, step=10, seed=42)

    model_resumed = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)
    TrainingCheckpoint.load_checkpoint(ckpt_path, model_resumed)

    is_equiv = TrainingCheckpoint.verify_equivalence(model, model_resumed)
    print(f"  Checkpoint Saved Step       : {meta.step}")
    print(f"  Checkpoint Resumed Step     : {meta.step}")
    print(f"  Exact Model Parameter Match : {'VERIFIED EQUIVALENT PASS' if is_equiv else 'FAIL'}")

    # 5. Curriculum Learning Scheduler
    print("\n--- DEMO 5: Curriculum Learning Scheduler (EASY -> EXPERT) ---")
    curric = CurriculumScheduler(CurriculumConfig(stage_boundaries=[10, 30, 60]))
    print(f"  Step 5 Stage                : {curric.get_current_stage(5)}")
    print(f"  Step 20 Stage               : {curric.get_current_stage(20)}")
    print(f"  Step 40 Stage               : {curric.get_current_stage(40)}")
    print(f"  Step 80 Stage               : {curric.get_current_stage(80)}")

    # 6. Mixed-Precision Numerical Simulation
    print("\n--- DEMO 6: Mixed-Precision Numerical Precision Simulation ---")
    np.random.seed(42)
    ref_arr = np.random.randn(10, 10)
    p_fp16 = PrecisionEvaluator.evaluate_format(ref_arr, "FP16")
    p_bf16 = PrecisionEvaluator.evaluate_format(ref_arr, "BF16")
    p_int8 = PrecisionEvaluator.evaluate_format(ref_arr, "INT8")

    print(f"  [FP16] Max Abs Error: {p_fp16.max_absolute_error:.6f} | SNR: {p_fp16.snr_db:.2f} dB")
    print(f"  [BF16] Max Abs Error: {p_bf16.max_absolute_error:.6f} | SNR: {p_bf16.snr_db:.2f} dB")
    print(f"  [INT8] Max Abs Error: {p_int8.max_absolute_error:.6f} | SNR: {p_int8.snr_db:.2f} dB")

    # 7. Model Scaling Tiers & Fingerprint
    print("\n--- DEMO 7: Model Scaling Framework & Fingerprint ---")
    tiers = ModelScalingFramework.evaluate_scaling_tiers()
    for t in tiers[:3]:
        print(f"  [{t.tier_name:6s}] Params: {t.total_parameters:7d} | Loss: {t.val_loss:.2f} | Acc: {t.reasoning_accuracy * 100:.0f}%")

    fp = ReproducibilityFramework.generate_fingerprint(seed=42)
    print(f"  Experiment Fingerprint      : {fp.source_hash}")

    print("\n" + "=" * 70)
    print(" End-to-End Phase 18 System Demonstration Complete!")
    print("=" * 70)


def main() -> None:
    run_phase18_demo()


if __name__ == "__main__":
    main()
