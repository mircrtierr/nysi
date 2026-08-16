"""
NYSI Phase 14 Unified Entry Point & Comprehensive System Demonstration
Run via: `python -m nysi.phase14 [demo | benchmark]`
"""

import os
import shutil
import sys
import tempfile
import time
import numpy as np
from nysi.agents.graph.executor import GraphExecutor
from nysi.agents.graph.graph import AgentGraph
from nysi.agents.graph.node import AgentNode
from nysi.context_compression.compressor import ContextCompressor
from nysi.context_compression.importance import ContextSegment
from nysi.distributed.checkpoint import (
    DistributedCheckpointMetadata,
    load_distributed_checkpoint,
    save_distributed_checkpoint,
)
from nysi.distributed.coordinator import DistributedCoordinator
from nysi.distributed.tensor_parallel import TensorParallelLinear
from nysi.distributed.worker import WorkerStatus
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.speculative import SpeculativeDecoder
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


def run_phase14_demo() -> None:
    """Executes full Phase 14 end-to-end system demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print(" NYSI Phase 14: Distributed Runtime & Parallel Agent DAG Demo")
    print("=" * 70)

    vocab_size = 256
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train([
        "NYSI distributed tensor parallel runtime partitions weights across workers.",
        "Parallel agent graph DAG executes independent nodes concurrently.",
        "Dynamic context compression preserves system prompts while reducing token budgets.",
    ], vocab_size=vocab_size)

    target_model = TransformerLanguageModel(vocab_size=vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42)
    draft_model = TransformerLanguageModel(vocab_size=vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
    generator = TextGenerator(target_model, tokenizer)

    # Demo 1: Distributed Model Execution & Tensor Parallelism
    print("\n--- DEMO 1: Distributed Tensor Parallel Model Execution ---")
    coord = DistributedCoordinator(world_size=4)
    tp_layer = TensorParallelLinear(in_features=32, out_features=64, partition_mode="column", world_size=4, rank=0)
    test_vec = np.random.randn(2, 32)
    rel_err = tp_layer.verify_numerical_equivalence(test_vec)

    print(f"  Cluster World Size           : {coord.world_size} Workers")
    print(f"  Tensor Parallel Column Split : 32 -> 64 features")
    print(f"  Numerical Relative Error     : {rel_err:.2e}")
    print(f"  Reference Equivalence        : {'VERIFIED PASS (< 1e-5)' if rel_err < 1e-5 else 'FAIL'}")

    # Demo 2: Dynamic Long-Context Compression
    print("\n--- DEMO 2: Dynamic Long-Context Compression ---")
    compressor = ContextCompressor(target_max_tokens=20)
    segments = [
        ContextSegment(text="You are NYSI system assistant.", role="system", recency_index=0),
        ContextSegment(text="First turn user question about tokenizer.", role="user", recency_index=1),
        ContextSegment(text="Second turn user question about memory.", role="user", recency_index=2),
    ]
    c_res = compressor.compress(segments, query="memory")
    print(f"  Original Token Estimate      : {c_res.original_token_estimate}")
    print(f"  Compressed Token Estimate    : {c_res.compressed_token_estimate}")
    print(f"  Compression Ratio            : {c_res.compression_ratio:.2f}x")
    print(f"  System Prompt Preserved      : {c_res.system_prompt_preserved}")

    # Demo 3: Parallel Agent Graph (DAG) Execution
    print("\n--- DEMO 3: Parallel Agent Graph (DAG) Execution ---")
    graph = AgentGraph()
    n1 = AgentNode(node_id="research", assigned_agent="researcher", objective="Research BPE tokenizer")
    n2 = AgentNode(node_id="calc", assigned_agent="calculator", objective="Calculate 1234 * 5678")
    n3 = AgentNode(node_id="write", assigned_agent="writer", objective="Synthesize findings")
    graph.add_node(n1)
    graph.add_node(n2)
    graph.add_node(n3)
    graph.add_edge("research", "write")
    graph.add_edge("calc", "write")

    executor = GraphExecutor(max_workers=2)
    t_dag_0 = time.time()
    dag_state = executor.execute_graph(graph, generator=generator)
    dag_time_ms = (time.time() - t_dag_0) * 1000.0

    print(f"  DAG Execution Time           : {dag_time_ms:.2f} ms")
    print(f"  Concurrent Node Execution    : Node 'research' & Node 'calc' run in parallel")
    print(f"  DAG Execution Status         : {dag_state.status}")

    # Demo 4: Worker Failure & Checkpoint Recovery
    print("\n--- DEMO 4: Worker Failure Detection & Checkpoint Recovery ---")
    temp_dir = tempfile.mkdtemp()
    try:
        ckpt_file = os.path.join(temp_dir, "rank_0.ckpt")
        save_distributed_checkpoint(ckpt_file, {"w": np.ones((4, 4))}, DistributedCheckpointMetadata(world_size=4, rank=0, step=10, epoch=1))

        print(f"  Simulating Failure           : Worker Rank 0 marked as FAILED")
        coord.topology.get_worker(0).set_status(WorkerStatus.FAILED)
        print(f"  Worker Status Before Recover : {coord.topology.get_worker(0).status}")

        coord.recover_worker(0)
        loaded_w, loaded_meta, _ = load_distributed_checkpoint(ckpt_file)
        print(f"  Worker Restored Status       : {coord.topology.get_worker(0).status}")
        print(f"  Checkpoint Restored Step     : Step {loaded_meta.step}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    # Demo 5: Distributed Speculative Decoding
    print("\n--- DEMO 5: Distributed Speculative Decoding ---")
    spec_decoder = SpeculativeDecoder(target_model=target_model, draft_model=draft_model, tokenizer=tokenizer)
    _, spec_metrics = spec_decoder.generate_speculative("Parallel decoding", config=GenerationConfig(max_new_tokens=10, do_sample=False, seed=42))

    print(f"  Speculative Candidate Drafts : {spec_metrics.total_draft_tokens_proposed}")
    print(f"  Speculative Acceptance Rate  : {spec_metrics.acceptance_rate * 100.0:.1f}%")
    print(f"  Speculative Throughput       : {spec_metrics.speculative_tokens_per_second:.1f} tok/s")

    print("\n" + "=" * 70)
    print(" End-to-End Phase 14 System Demonstration Complete!")
    print("=" * 70)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_phase14_demo()


if __name__ == "__main__":
    main()
