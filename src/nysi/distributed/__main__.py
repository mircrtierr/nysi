"""
Distributed Runtime CLI Entry Point
Run via: `python -m nysi.distributed [status | workers | topology | benchmark | demo]`
"""

import sys
import numpy as np
from nysi.distributed.coordinator import DistributedCoordinator
from nysi.distributed.pipeline import PipelineScheduler
from nysi.distributed.tensor_parallel import TensorParallelLinear


def print_status() -> None:
    """Prints status of cluster topology and workers."""
    coord = DistributedCoordinator(world_size=4)
    print("=" * 65)
    print(" NYSI Distributed Compute Cluster Status")
    print("=" * 65)
    st = coord.get_cluster_status()
    print(f"  World Size           : {st['world_size']}")
    print(f"  Registered Workers   : {st['registered_workers']}")
    for r, w in st["workers"].items():
        print(f"  [Rank {r}] {w['worker_id']} - Host: {w['hostname']}, PID: {w['pid']}, Status: {w['status']}")
    print("=" * 65)


def run_benchmark() -> None:
    """Runs Tensor Parallel and Pipeline Parallel benchmark execution."""
    print("=" * 65)
    print(" NYSI Distributed Runtime Benchmarking (Tensor & Pipeline)")
    print("=" * 65)

    # 1. Tensor Parallel Numerical Equivalence Benchmark
    tp_layer = TensorParallelLinear(in_features=64, out_features=128, partition_mode="column", world_size=4, rank=0)
    test_in = np.random.randn(2, 64)
    rel_err = tp_layer.verify_numerical_equivalence(test_in)

    print(f"  Tensor Parallel Column Split (World Size 4):")
    print(f"    Numerical Error vs FP32 Reference : {rel_err:.2e} (Threshold < 1e-5)")
    print(f"    Numerical Equivalence Verdict     : {'PASS' if rel_err < 1e-5 else 'FAIL'}")

    # 2. Pipeline Parallel 1F1B Micro-batching Benchmark
    pipe_sched = PipelineScheduler(num_stages=4, num_micro_batches=4)
    pipe_in = np.random.randn(8, 32)
    pipe_out, metrics = pipe_sched.execute_pipeline(pipe_in)

    print(f"\n  Pipeline Parallel Scheduling (4 Stages, 4 Micro-batches):")
    print(f"    Pipeline Execution Time : {metrics.total_pipeline_time_sec * 1000.0:.2f} ms")
    print(f"    Bubble Overhead         : {metrics.bubble_overhead_pct:.1f}%")
    print(f"    Micro-batch Utilization : {metrics.micro_batch_utilization:.1f}%")
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "status", "workers", "topology"):
        print_status()
    elif args[0] in ("benchmark", "demo"):
        run_benchmark()


if __name__ == "__main__":
    main()
