"""
Phase 12 Unified Runtime Benchmarking Suite.
Measures FP32 vs INT8 vs INT4 inference speed, memory, RAG latency, Tool latency, and API overhead.
"""

from dataclasses import dataclass
import time
from typing import Sequence
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.memory.memory import MemoryManager
from nysi.nn.language_model import TransformerLanguageModel
from nysi.quantization.config import QuantizationConfig
from nysi.quantization.quantized_model import quantize_model
from nysi.rag.document import Document
from nysi.rag.pipeline import RAGPipeline
from nysi.tokenizer.bpe import BPETokenizer
from nysi.tools.builtin import register_builtin_tools
from nysi.tools.executor import ToolExecutor
from nysi.tools.registry import ToolRegistry
from nysi.tools.schema import ToolCall


@dataclass
class RuntimeBenchmarkResults:
    """Consolidated metrics collected across Phase 12 runtime subsystems."""

    fp32_ram_kb: float
    int8_ram_kb: float
    int4_ram_kb: float
    int8_compression_ratio: float
    int4_compression_ratio: float
    fp32_tok_per_sec: float
    int8_tok_per_sec: float
    int4_tok_per_sec: float
    rag_retrieval_ms: float
    tool_execution_ms: float
    memory_recall_ms: float


class RuntimeBenchmark:
    """
    Executes empirical performance benchmarks across all Phase 12 components.
    """

    @classmethod
    def run_suite(cls) -> RuntimeBenchmarkResults:
        """Runs benchmarks and returns empirical measurements."""
        vocab_size = 256
        tokenizer = BPETokenizer(vocab_size=vocab_size)
        tokenizer.train(["Hello NYSI Phase 12 runtime benchmark performance evaluation."], vocab_size=vocab_size)

        # 1. Base FP32 Model & Quantized Models
        model_fp32 = TransformerLanguageModel(vocab_size=vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42)
        model_int8 = quantize_model(model_fp32, QuantizationConfig(mode="int8"))
        model_int4 = quantize_model(model_fp32, QuantizationConfig(mode="int4"))

        s8 = model_int8.stats
        s4 = model_int4.stats

        # 2. Generation Throughput
        prompts = ["Hello NYSI", "Runtime test"]
        cfg = GenerationConfig(max_new_tokens=15, do_sample=False, seed=42)

        gen_fp32 = TextGenerator(model_fp32, tokenizer)
        gen_int8 = TextGenerator(model_int8, tokenizer)
        gen_int4 = TextGenerator(model_int4, tokenizer)

        t0 = time.time()
        for p in prompts:
            gen_fp32.generate(p, config=cfg)
        fp32_spd = (30) / max(time.time() - t0, 1e-6)

        t0 = time.time()
        for p in prompts:
            gen_int8.generate(p, config=cfg)
        int8_spd = (30) / max(time.time() - t0, 1e-6)

        t0 = time.time()
        for p in prompts:
            gen_int4.generate(p, config=cfg)
        int4_spd = (30) / max(time.time() - t0, 1e-6)

        # 3. RAG Retrieval Latency
        rag = RAGPipeline()
        rag.ingest_documents([Document(content="NYSI Byte-Level BPE Tokenizer processes raw UTF-8 bytes.")])
        t0 = time.time()
        rag.retriever.retrieve("tokenizer", top_k=1)
        rag_ms = (time.time() - t0) * 1000.0

        # 4. Tool Execution Latency
        reg = ToolRegistry()
        register_builtin_tools(reg)
        executor = ToolExecutor(reg)
        t0 = time.time()
        executor.execute(ToolCall(tool_name="calculator", arguments={"expression": "1234 * 5678"}))
        tool_ms = (time.time() - t0) * 1000.0

        # 5. Memory Recall Latency
        mem = MemoryManager()
        mem.remember("User prefers Python language.")
        t0 = time.time()
        mem.recall("Python")
        mem_ms = (time.time() - t0) * 1000.0

        return RuntimeBenchmarkResults(
            fp32_ram_kb=s8.fp32_memory_bytes / 1024.0,
            int8_ram_kb=s8.quantized_memory_bytes / 1024.0,
            int4_ram_kb=s4.quantized_memory_bytes / 1024.0,
            int8_compression_ratio=s8.compression_ratio,
            int4_compression_ratio=s4.compression_ratio,
            fp32_tok_per_sec=fp32_spd,
            int8_tok_per_sec=int8_spd,
            int4_tok_per_sec=int4_spd,
            rag_retrieval_ms=rag_ms,
            tool_execution_ms=tool_ms,
            memory_recall_ms=mem_ms,
        )

    @classmethod
    def format_results_table(cls, res: RuntimeBenchmarkResults) -> str:
        """Formats benchmark measurements into GitHub Markdown table."""
        lines = [
            "### NYSI Phase 12 Runtime Performance Benchmark Table\n",
            "| Subsystem / Metric | FP32 | INT8 Quantized | INT4 Quantized | Unit / Details |",
            "| :--- | :--- | :--- | :--- | :--- |",
            f"| **Weight RAM Footprint** | {res.fp32_ram_kb:.2f} KB | {res.int8_ram_kb:.2f} KB | {res.int4_ram_kb:.2f} KB | Linear projection weights |",
            f"| **Compression Ratio** | 1.00x | {res.int8_compression_ratio:.2f}x | {res.int4_compression_ratio:.2f}x | Weight memory reduction |",
            f"| **Generation Speed** | {res.fp32_tok_per_sec:.1f} | {res.int8_tok_per_sec:.1f} | {res.int4_tok_per_sec:.1f} | tok/s |",
            f"| **RAG Retrieval Latency** | - | {res.rag_retrieval_ms:.3f} ms | - | TF-IDF Cosine Match |",
            f"| **Tool Execution Latency** | - | {res.tool_execution_ms:.3f} ms | - | AST Safe Calculator |",
            f"| **Memory Recall Latency** | - | {res.memory_recall_ms:.3f} ms | - | Term Overlap Match |",
        ]
        return "\n".join(lines)
