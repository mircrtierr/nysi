"""
Model Scaling Benchmark V2 executing reproducible scaling experiments across model families.
"""

from dataclasses import asdict, dataclass
import json
import os
import shutil
import tempfile
import time
from typing import Any
import numpy as np
from nysi.data.sharding import ShardedTokenDataset, TokenShard
from nysi.training.compute import ComputeEstimator
from nysi.training.config import PretrainingConfig
from nysi.training.pretrain import PretrainingEngine


@dataclass
class BenchmarkResultV2:
    """Result of a single model scaling benchmark experiment (V2)."""

    model_name: str
    d_model: int
    num_layers: int
    num_heads: int
    d_ff: int
    parameter_count: int
    initial_loss: float
    final_loss: float
    perplexity: float
    tokens_per_second: float
    avg_step_time_ms: float
    elapsed_time_sec: float
    checkpoint_size_bytes: int
    estimated_flops: float
    estimated_ram_mb: float


class ScalingBenchmark:
    """
    Scaling Benchmark V2 executing reproducible pretraining experiments across model scales
    from Tiny (D=16, L=1) up to Large (D=128, L=4).
    """

    DEFAULT_FAMILIES = [
        ("Tiny", 16, 2, 1, 32),
        ("Small", 32, 4, 2, 64),
        ("Medium", 64, 4, 4, 128),
        ("Large", 128, 8, 4, 256),
    ]

    def run_benchmark(
        self,
        steps: int = 5,
        vocab_size: int = 100,
        seq_len: int = 16,
        seed: int = 42,
        models: list[str] | None = None,
    ) -> list[BenchmarkResultV2]:
        """Runs model scaling benchmarks across model families."""
        target_families = self.DEFAULT_FAMILIES
        if models:
            selected_names = [m.lower() for m in models]
            target_families = [f for f in self.DEFAULT_FAMILIES if f[0].lower() in selected_names]

        # Generate synthetic benchmark token dataset
        rng = np.random.default_rng(seed)
        sample_tokens = rng.integers(0, vocab_size, size=2000, dtype=np.int64)
        shard = TokenShard(shard_id=0, token_ids=sample_tokens)
        dataset = ShardedTokenDataset(shards=[shard], seq_len=seq_len, val_ratio=0.1, seed=seed)

        results: list[BenchmarkResultV2] = []

        for name, d_model, num_heads, num_layers, d_ff in target_families:
            temp_dir = tempfile.mkdtemp()
            try:
                cfg = PretrainingConfig(
                    vocab_size=vocab_size,
                    d_model=d_model,
                    num_heads=num_heads,
                    num_layers=num_layers,
                    d_ff=d_ff,
                    max_seq_len=seq_len,
                    batch_size=4,
                    learning_rate=2e-3,
                    warmup_steps=2,
                    total_steps=steps,
                    validation_interval=steps,
                    checkpoint_interval=steps,
                    seed=seed,
                    checkpoint_dir=temp_dir,
                )

                engine = PretrainingEngine(cfg)
                param_count = engine.model.parameter_count()

                compute_est = ComputeEstimator.estimate(param_count, steps * 4 * seq_len)

                t0 = time.time()
                history = engine.train(dataset)
                elapsed = time.time() - t0

                init_loss = history.metrics_list[0].training_loss
                final_loss = history.metrics_list[-1].training_loss
                final_ppl = history.metrics_list[-1].perplexity or 1e9

                total_tok = steps * 4 * seq_len
                tok_sec = total_tok / max(elapsed, 1e-6)
                avg_step_ms = (elapsed / steps) * 1000.0

                ckpt_file = os.path.join(temp_dir, f"ckpt_step_{steps:06d}.pkl")
                ckpt_size = os.path.getsize(ckpt_file) if os.path.exists(ckpt_file) else 0

                res = BenchmarkResultV2(
                    model_name=name,
                    d_model=d_model,
                    num_layers=num_layers,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    parameter_count=param_count,
                    initial_loss=float(init_loss),
                    final_loss=float(final_loss),
                    perplexity=float(final_ppl),
                    tokens_per_second=float(tok_sec),
                    avg_step_time_ms=float(avg_step_ms),
                    elapsed_time_sec=float(elapsed),
                    checkpoint_size_bytes=ckpt_size,
                    estimated_flops=compute_est.total_training_flops,
                    estimated_ram_mb=compute_est.estimated_total_memory_mb,
                )
                results.append(res)
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)

        return results

    def save_json(self, results: list[BenchmarkResultV2], filepath: str) -> None:
        """Saves benchmark results to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = [asdict(r) for r in results]
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
