"""
NYSI Phase 13 Unified Entry Point & Comprehensive System Demonstration
Run via: `python -m nysi.phase13 [demo | benchmark | evaluate | inspect]`
"""

import sys
import time
from nysi.agents.coordinator import AgentCoordinator
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.speculative import SpeculativeDecoder
from nysi.memory.memory import MemoryManager
from nysi.nn.language_model import TransformerLanguageModel
from nysi.rag.document import Document
from nysi.rag.pipeline import RAGPipeline
from nysi.tokenizer.bpe import BPETokenizer
from nysi.tools.builtin import register_builtin_tools
from nysi.tools.registry import ToolRegistry


def run_phase13_demo() -> None:
    """Executes full Phase 13 end-to-end system demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print(" NYSI Phase 13: Unified Semantic Intelligence & Speculative Decoding Demo")
    print("=" * 70)

    vocab_size = 256
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train([
        "The NYSI dense embedding model projects tokens into continuous L2-normalized vectors.",
        "Multi-agent coordinator dispatches task steps across specialized research and calculator agents.",
        "Speculative decoding uses a smaller draft model to accelerate target model generation.",
    ], vocab_size=vocab_size)

    target_model = TransformerLanguageModel(vocab_size=vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42)
    draft_model = TransformerLanguageModel(vocab_size=vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
    generator = TextGenerator(target_model, tokenizer)

    # 1. Subsystem 13A: Dense Semantic Embeddings & Hybrid RAG
    print("\n--- SUBSYSTEM 13A: Dense Semantic Vector Embeddings & Hybrid RAG ---")
    emb_model = DenseEmbeddingModel()
    pipeline = RAGPipeline(embedding_model=emb_model)
    pipeline.ingest_documents([
        Document(content="The NYSI memory subsystem persists user facts locally.", doc_id="doc1"),
        Document(content="Dense embeddings enable semantic vector search without third-party frameworks.", doc_id="doc2"),
    ])

    query = "How does NYSI store memories?"
    rag_res = pipeline.generate_rag_response(
        query=query,
        generator=generator,
        mode="hybrid",
        config=GenerationConfig(max_new_tokens=15, seed=42),
    )
    print(f"Query            : '{query}'")
    print(f"Retrieval Mode   : HYBRID (Lexical TF-IDF + Dense Semantic Vector)")
    print(f"Retrieved Chunks : {len(rag_res.rag_context.results)}")
    print(f"Retrieval Time   : {rag_res.metrics.retrieval_latency_ms:.2f} ms")
    print(f"Generated Answer : '{rag_res.response_text}'")

    # 2. Subsystem 13B: Multi-Agent Orchestration Engine
    print("\n--- SUBSYSTEM 13B: Multi-Agent Orchestration Engine ---")
    tool_reg = ToolRegistry()
    register_builtin_tools(tool_reg)
    mem_mgr = MemoryManager()
    mem_mgr.remember("User prefers Python language.")

    coord = AgentCoordinator()
    agent_obj = "Research NYSI tokenizer architecture and calculate 1234 * 5678"
    agent_output = coord.coordinate(
        objective=agent_obj,
        generator=generator,
        rag_pipeline=pipeline,
        tool_registry=tool_reg,
        memory_mgr=mem_mgr,
    )
    print(f"Multi-Agent Objective: '{agent_obj}'")
    print(agent_output)

    # 3. Subsystem 13C: Mathematically Correct Speculative Decoding
    print("\n--- SUBSYSTEM 13C: Mathematically Correct Speculative Decoding ---")
    spec_decoder = SpeculativeDecoder(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
    )

    spec_prompt = "Speculative generation"
    spec_res, metrics = spec_decoder.generate_speculative(
        spec_prompt,
        config=GenerationConfig(max_new_tokens=15, do_sample=False, seed=42),
        draft_length=3,
    )

    print(f"Prompt Text       : '{spec_prompt}'")
    print(f"Draft Proposed    : {metrics.total_draft_tokens_proposed}")
    print(f"Draft Accepted    : {metrics.total_draft_tokens_accepted}")
    print(f"Acceptance Rate   : {metrics.acceptance_rate * 100.0:.1f}%")
    print(f"Speculative tok/s : {metrics.speculative_tokens_per_second:.1f} tok/s")
    print(f"Normal tok/s      : {metrics.normal_tokens_per_second:.1f} tok/s")
    print(f"Speedup Factor    : {metrics.speedup_factor:.2f}x")

    print("\n" + "=" * 70)
    print(" End-to-End Phase 13 Unified Intelligence Demonstration Complete!")
    print("=" * 70)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_phase13_demo()


if __name__ == "__main__":
    main()
