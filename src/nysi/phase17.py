"""
NYSI Phase 17 System Demonstration Entry Point
Run via: `python -m nysi.phase17 demo`
"""

import sys
import numpy as np
from nysi.alignment.advantage import GAE
from nysi.alignment.dpo import DPOLoss
from nysi.alignment.ppo import PPOConfig, PPOTrainer
from nysi.inference.page_pool import KVPagePool
from nysi.inference.paged_kv_cache import PagedKVCache
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.research.phase17_benchmark import Phase17MasterBenchmark
from nysi.research.reproducibility import ReproducibilityFramework


def run_phase17_demo() -> None:
    """Executes full Phase 17 end-to-end demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print(" NYSI Phase 17: Sparse MoE, Paged KV Cache & Alignment Demo")
    print("=" * 70)

    # 1. Sparse MoE Top-2 Routing Demo
    print("\n--- DEMO 1: Sparse Mixture-of-Experts (MoE) Top-2 Routing ---")
    cfg_moe = MoEConfig(d_model=32, d_ff=128, num_experts=8, top_k=2)
    moe = SparseMoELayer(cfg_moe, seed=42)
    x_tok = np.random.randn(1, 4, 32)
    out_moe = moe.forward(x_tok)

    routing = moe.last_routing
    print(f"  MoE Architecture            : {moe.num_experts} Experts | Top-{moe.top_k} Routing")
    print(f"  Total Parameters            : {moe.parameter_count()}")
    print(f"  Active Params per Token     : {moe.active_parameter_count()}")
    print(f"  Routing Entropy             : {routing.routing_entropy:.3f}")
    print(f"  Auxiliary Load Balance Loss : {routing.auxiliary_loss:.4f}")

    # 2. Paged KV Cache & Prefix Sharing Demo
    print("\n--- DEMO 2: Paged KV Cache & Prefix Sharing (Copy-On-Write) ---")
    pool = KVPagePool(num_pages=32, num_layers=2, num_kv_heads=2, tokens_per_page=16, head_dim=16)
    seq_a = PagedKVCache(pool, sequence_id=0)

    k_pref = np.random.randn(1, 2, 32, 16)
    v_pref = np.random.randn(1, 2, 32, 16)
    seq_a.update(0, k_pref, v_pref)
    seq_a.update(1, k_pref, v_pref)

    # Fork sequence B sharing prefix pages
    seq_b = seq_a.fork(new_sequence_id=1)
    print(f"  Sequence A Pages Allocated  : {seq_a.page_count} pages")
    print(f"  Sequence B Forked Pages     : {seq_b.page_count} pages (Shared Prefix)")
    print(f"  Pool Allocated Pages        : {pool.allocated_pages()} / {pool.num_pages}")

    # Append unique token to seq_b (triggers Copy-On-Write)
    seq_b.update(0, np.random.randn(1, 2, 1, 16), np.random.randn(1, 2, 1, 16))
    seq_b.update(1, np.random.randn(1, 2, 1, 16), np.random.randn(1, 2, 1, 16))
    print(f"  Seq B COW Page Split Pool   : {pool.allocated_pages()} allocated pages")

    # 3. Direct Preference Optimization (DPO) Loss Demo
    print("\n--- DEMO 3: Direct Preference Optimization (DPO) Loss ---")
    dpo = DPOLoss(beta=0.1)
    pi_c, pi_r = np.array([-1.2]), np.array([-2.8])
    ref_c, ref_r = np.array([-1.5]), np.array([-1.8])

    loss_val, r_c, r_r, margin = dpo.compute_loss(pi_c, pi_r, ref_c, ref_r)
    print(f"  DPO Loss Value              : {loss_val:.4f}")
    print(f"  Implicit Chosen Reward      : {r_c:+.4f}")
    print(f"  Implicit Rejected Reward    : {r_r:+.4f}")
    print(f"  Reward Margin               : {margin:+.4f}")

    # 4. Proximal Policy Optimization (PPO) & GAE Demo
    print("\n--- DEMO 4: PPO Clipped Objective & GAE Advantage Estimation ---")
    ppo = PPOTrainer(PPOConfig(clip_eps=0.2))
    rewards = np.array([0.5, 0.2, 1.0])
    values = np.array([0.3, 0.4, 0.8, 0.0])

    returns, advs = GAE.compute_advantages(rewards, values)
    advs_norm = GAE.normalize(advs)

    old_logps = np.array([-0.5, -0.6, -0.2])
    new_logps = np.array([-0.4, -0.7, -0.1])
    p_loss, clip_frac, approx_kl = ppo.compute_policy_loss(old_logps, new_logps, advs_norm)

    print(f"  GAE Normalized Advantages   : {np.round(advs_norm, 3)}")
    print(f"  PPO Clipped Policy Loss     : {p_loss:.4f}")
    print(f"  PPO Clip Fraction           : {clip_frac * 100.0:.1f}%")
    print(f"  Approximate KL Divergence   : {approx_kl:.4f}")

    # 5. Master Benchmark & Fingerprint
    print("\n--- DEMO 5: Master Benchmarking & Reproducibility ---")
    fp = ReproducibilityFramework.generate_fingerprint(seed=42)
    print(f"  Experiment Fingerprint      : {fp.source_hash}")

    print("\n" + "=" * 70)
    print(" End-to-End Phase 17 System Demonstration Complete!")
    print("=" * 70)


def main() -> None:
    run_phase17_demo()


if __name__ == "__main__":
    main()
