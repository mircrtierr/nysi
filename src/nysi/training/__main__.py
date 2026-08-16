"""
NYSI Training & Pretraining CLI Executable V2
Run via: `python -m nysi.training [command] [args]`
"""

import json
import os
import shutil
import sys
import tempfile
import numpy as np
from nysi.data.corpus import CorpusCleaner, CorpusStatistics, TextCorpus
from nysi.data.persistence import load_dataset, save_dataset
from nysi.data.sharding import ShardedTokenDataset, TokenShard
from nysi.data.validation import validate_dataset
from nysi.training.benchmark import ScalingBenchmark
from nysi.training.checkpoint import load_checkpoint, load_training_checkpoint
from nysi.training.compute import ComputeEstimator
from nysi.training.config import PretrainingConfig
from nysi.training.evaluation import Evaluator
from nysi.training.experiment import ExperimentTracker
from nysi.training.pretrain import PretrainingEngine


def main() -> None:
    """CLI Entry Point for NYSI Training & Pretraining Subsystem V2."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_training_demo()
        return

    command = args[0].lower()

    if command == "corpus":
        path = args[1] if len(args) > 1 else "."
        corpus = TextCorpus()
        docs = corpus.load_directory(path) if os.path.isdir(path) else corpus.load_file(path)

        stats = CorpusStatistics.calculate(docs)
        print("=" * 60)
        print(" NYSI Corpus Pipeline Statistics")
        print("=" * 60)
        print(f"Path               : {path}")
        print(f"Total Documents    : {stats.total_documents}")
        print(f"Total Characters   : {stats.total_characters}")
        print(f"Total Bytes        : {stats.total_bytes}")
        print(f"Average Doc Length : {stats.avg_doc_length_chars:.1f} chars")
        print(f"Min Doc Length     : {stats.min_doc_length_chars} chars")
        print(f"Max Doc Length     : {stats.max_doc_length_chars} chars")
        print("=" * 60)

    elif command == "prepare":
        path = args[1] if len(args) > 1 else "."
        out_dir = ".nysi/dataset"
        if "--output" in args:
            idx = args.index("--output")
            if idx + 1 < len(args):
                out_dir = args[idx + 1]

        corpus = TextCorpus()
        docs = corpus.load_directory(path) if os.path.isdir(path) else corpus.load_file(path)
        full_text = "\n\n".join(docs)

        tokens = np.frombuffer(full_text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        shard = TokenShard(shard_id=0, token_ids=tokens)
        dataset = ShardedTokenDataset(shards=[shard], seq_len=128, val_ratio=0.1)

        save_dataset(dataset, out_dir)
        print("=" * 60)
        print(" NYSI Dataset Preparation V2")
        print("=" * 60)
        print(f"Output Directory  : {out_dir}")
        print(f"Total Tokens      : {len(tokens)}")
        print(f"Train Tokens      : {len(dataset.train_tokens)}")
        print(f"Validation Tokens : {len(dataset.val_tokens)}")
        print("=" * 60)

    elif command == "validate":
        target_dir = args[1] if len(args) > 1 else ".nysi/dataset"
        valid, report = validate_dataset(target_dir)
        print("=" * 60)
        print(" NYSI Dataset Integrity Validation")
        print("=" * 60)
        print(f"Target Directory  : {target_dir}")
        print(f"Validation Status : {'PASSED' if valid else 'FAILED'}")
        print(f"Shards Checked    : {report['num_shards_checked']}")
        print(f"Total Tokens      : {report['total_tokens']}")
        if report["errors"]:
            print("\nValidation Errors:")
            for err in report["errors"]:
                print(f"  - {err}")
        print("=" * 60)
        if not valid:
            sys.exit(1)

    elif command == "benchmark":
        print("=" * 60)
        print(" NYSI Model Scaling Benchmark V2")
        print("=" * 60)
        benchmark = ScalingBenchmark()
        results = benchmark.run_benchmark(steps=10)

        for res in results:
            print(f"\n{res.model_name}:")
            print(f"  d_model={res.d_model}, num_layers={res.num_layers}, num_heads={res.num_heads}, d_ff={res.d_ff}")
            print(f"  Parameters      : {res.parameter_count:,}")
            print(f"  Loss            : {res.initial_loss:.4f} -> {res.final_loss:.4f}")
            print(f"  Perplexity      : {res.perplexity:.2f}")
            print(f"  Tokens/Sec      : {res.tokens_per_second:.1f}")
            print(f"  Step Time       : {res.avg_step_time_ms:.1f} ms")
            print(f"  Elapsed Time    : {res.elapsed_time_sec:.3f} sec")
            print(f"  Checkpoint Size : {res.checkpoint_size_bytes:,} bytes")
            print(f"  Estimated FLOPs : {res.estimated_flops:e}")
            print(f"  Estimated RAM   : {res.estimated_ram_mb:.2f} MB")
        print("=" * 60)

    elif command in ("estimate-compute", "compute"):
        params = 23652
        tokens = 100000
        if "--params" in args:
            idx = args.index("--params")
            if idx + 1 < len(args):
                params = int(args[idx + 1])
        if "--tokens" in args:
            idx = args.index("--tokens")
            if idx + 1 < len(args):
                tokens = int(args[idx + 1])

        est = ComputeEstimator.estimate(params, tokens)
        print("=" * 60)
        print(" NYSI Model Compute & Memory Estimator")
        print("=" * 60)
        print(f"Parameter Count   : {est.parameter_count:,}")
        print(f"Total Tokens      : {est.total_tokens:,}")
        print(f"Fwd FLOPs/Token   : {est.forward_flops_per_token:,}")
        print(f"Bwd FLOPs/Token   : {est.backward_flops_per_token:,}")
        print(f"Total FLOPs/Token : {est.total_flops_per_token:,}")
        print(f"Total Training FLOPs: {est.total_training_flops:e}")
        print(f"Total GigaFLOPs   : {est.total_gigaflops:.2f} GFLOPs")
        print(f"Total TeraFLOPs   : {est.total_teraflops:.4f} TFLOPs")
        print(f"Estimated RAM Footprint: {est.estimated_total_memory_mb:.2f} MB")
        print("=" * 60)

    elif command in ("inspect-checkpoint", "inspect"):
        path = args[1] if len(args) > 1 else ".nysi/checkpoints/ckpt_latest.pkl"
        try:
            ckpt = load_training_checkpoint(path, model=None, restore_rng=False)
            print("=" * 60)
            print(" NYSI Checkpoint Inspector V2")
            print("=" * 60)
            print(f"Checkpoint File  : {path}")
            print(f"Global Step      : {ckpt.get('step')}")
            print(f"Epoch            : {ckpt.get('epoch')}")
            print(f"Best Val Loss    : {ckpt.get('best_val_loss')}")
            print("=" * 60)
        except Exception as e:
            print(f"Error loading checkpoint '{path}': {e}")


def run_training_demo() -> None:
    """Runs a complete synthetic pretraining demonstration and scaling benchmark V2."""
    print("=" * 65)
    print(" NYSI Phase 9: Large-Scale Training Infrastructure Demonstration")
    print("=" * 65)

    temp_dir = tempfile.mkdtemp()
    try:
        sample_doc = (
            "NYSI is an experimental language model and autonomous coding agent. "
            "It is implemented completely from scratch using Python and NumPy with zero third-party ML frameworks."
        )

        cleaner = CorpusCleaner()
        clean_text = cleaner.clean_text(sample_doc)
        stats = CorpusStatistics.calculate([clean_text])

        print("1. Streaming & Corpus Pipeline:")
        print(f"   Documents  : {stats.total_documents}")
        print(f"   Characters : {stats.total_characters}")
        print(f"   Bytes      : {stats.total_bytes}")

        # Create Sharded Token Dataset
        tokens = np.frombuffer(clean_text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        shard = TokenShard(shard_id=0, token_ids=tokens)
        dataset = ShardedTokenDataset(shards=[shard], seq_len=16, val_ratio=0.2, seed=42)

        print("\n2. Sharding & Gradient Accumulation:")
        print(f"   Total Tokens : {len(tokens)}")
        print(f"   Train Tokens : {len(dataset.train_tokens)}")
        print(f"   Val Tokens   : {len(dataset.val_tokens)}")

        # Pretrain Model with Gradient Accumulation (micro_batch=2, accum_steps=2)
        config = PretrainingConfig(
            vocab_size=256,
            d_model=16,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            max_seq_len=16,
            batch_size=2,
            gradient_accumulation_steps=2,
            learning_rate=2e-3,
            warmup_steps=3,
            total_steps=20,
            validation_interval=10,
            checkpoint_interval=20,
            seed=42,
            checkpoint_dir=temp_dir,
        )

        engine = PretrainingEngine(config)
        history = engine.train(dataset)

        init_loss = history.metrics_list[0].training_loss
        final_loss = history.metrics_list[-1].training_loss
        final_ppl = history.metrics_list[-1].perplexity

        print("\n3. Pretraining & Accumulation Convergence:")
        print(f"   Micro Batch Size : 2")
        print(f"   Accumulation Step: 2 (Effective Batch Size: 4)")
        print(f"   Initial Loss     : {init_loss:.4f}")
        print(f"   Final Loss       : {final_loss:.4f}")
        print(f"   Loss Reduction   : {((init_loss - final_loss) / init_loss) * 100:.1f}%")
        print(f"   Final PPL        : {final_ppl:.2f}")

        print("\n4. Compute FLOPs Estimate:")
        est = ComputeEstimator.estimate(engine.model.parameter_count(), 20 * 4 * 16)
        print(f"   Parameters       : {est.parameter_count:,}")
        print(f"   Total FLOPs      : {est.total_training_flops:e} ({est.total_gigaflops:.4f} GFLOPs)")
        print(f"   Estimated RAM    : {est.estimated_total_memory_mb:.2f} MB")

        print("\n5. Scaling Benchmark V2 Summary:")
        benchmark = ScalingBenchmark()
        results = benchmark.run_benchmark(steps=5)
        for r in results:
            print(f"   {r.model_name:<16} | Params: {r.parameter_count:>7,} | Loss: {r.final_loss:.4f} | Tok/s: {r.tokens_per_second:.1f}")

        print("=" * 65)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
