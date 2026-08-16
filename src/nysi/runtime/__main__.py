"""
Phase 12 Intelligent Runtime CLI & End-to-End System Demonstration.
Run via: `python -m nysi.runtime [demo | benchmark]`
"""

import sys
from nysi.chat.session import ChatSession
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.memory.memory import MemoryManager
from nysi.nn.language_model import TransformerLanguageModel
from nysi.rag.document import Document
from nysi.rag.pipeline import RAGPipeline
from nysi.runtime.benchmark import RuntimeBenchmark
from nysi.tokenizer.bpe import BPETokenizer
from nysi.tools.builtin import register_builtin_tools
from nysi.tools.executor import ToolExecutor
from nysi.tools.parser import ToolParser
from nysi.tools.registry import ToolRegistry


def run_e2e_demo() -> None:
    """Executes full end-to-end Phase 12 Intelligent Runtime Demonstration."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 70)
    print(" NYSI Phase 12: Intelligent Local AI Runtime Demonstration")
    print("=" * 70)

    # 1. Model & Tokenizer Initialization
    vocab_size = 256
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train([
        "The NYSI Byte-Level BPE Tokenizer processes raw UTF-8 text into subword token IDs.",
        "User prefers Python programming language for building neural networks.",
        "Safe AST math calculator evaluates basic arithmetic expressions.",
    ], vocab_size=vocab_size)

    model = TransformerLanguageModel(vocab_size=vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42)
    generator = TextGenerator(model, tokenizer)

    # 2. Demonstration Part 1: RAG Query & Context Retrieval
    print("\n--- DEMO 1: Retrieval-Augmented Generation (RAG) ---")
    rag = RAGPipeline()
    rag.ingest_documents([
        Document(content="The NYSI BPE tokenizer processes raw UTF-8 bytes into subwords."),
        Document(content="Pre-LN Transformer blocks compose LayerNorm, Multi-Head Attention, and FFN."),
    ])

    rag_prompt = "What does the NYSI tokenizer do?"
    rag_res = rag.generate_rag_response(
        query=rag_prompt,
        generator=generator,
        config=GenerationConfig(max_new_tokens=15, seed=42),
    )
    print(f"User Query      : '{rag_prompt}'")
    print(f"Retrieved Chunks: {len(rag_res.rag_context.results)}")
    print(f"Retrieval Time  : {rag_res.metrics.retrieval_latency_ms:.2f} ms")
    print(f"Model Answer    : '{rag_res.response_text}'")

    # 3. Demonstration Part 2: Tool Calling & AST Calculator Execution
    print("\n--- DEMO 2: Secure Tool Calling & Execution ---")
    tool_registry = ToolRegistry()
    register_builtin_tools(tool_registry)
    tool_executor = ToolExecutor(tool_registry)

    simulated_model_output = 'To compute 1234 * 5678, I call the tool: <TOOL_CALL>{"name": "calculator", "arguments": {"expression": "1234 * 5678"}}</TOOL_CALL>'
    parsed_calls = ToolParser.parse_tool_calls(simulated_model_output)

    print(f"Model Output Text : '{simulated_model_output}'")
    print(f"Parsed Tool Calls : {len(parsed_calls)}")
    if parsed_calls:
        res = tool_executor.execute(parsed_calls[0])
        print(f"Tool Call Target  : '{res.tool_name}' with args {parsed_calls[0].arguments}")
        print(f"Execution Success : {res.success}")
        print(f"Tool Result Output: {res.output}")

    # 4. Demonstration Part 3: Long-Term Memory Store & Recall
    print("\n--- DEMO 3: Persistent Short-Term & Long-Term Memory ---")
    memory_mgr = MemoryManager()
    memory_mgr.remember("User prefers Python programming language.", importance=2.0)
    memory_mgr.remember("User lives in San Francisco.", importance=1.0)

    mem_query = "What programming language do I prefer?"
    recalled_mems = memory_mgr.recall(mem_query, top_k=1)
    print(f"Memory Query    : '{mem_query}'")
    print(f"Recalled Memory : '{recalled_mems[0].content}'" if recalled_mems else "No memory found.")

    print("\n" + "=" * 70)
    print(" End-to-End Demonstration Complete!")
    print("=" * 70)


def run_benchmark_cmd() -> None:
    """Executes Phase 12 Runtime Performance Benchmarking."""
    print("Running Phase 12 Runtime Performance Benchmark Suite...\n")
    results = RuntimeBenchmark.run_suite()
    print(RuntimeBenchmark.format_results_table(results))


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_e2e_demo()
    elif args[0] == "benchmark":
        run_benchmark_cmd()


if __name__ == "__main__":
    main()
