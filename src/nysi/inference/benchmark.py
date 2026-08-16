"""
Inference Benchmark measuring TTFT, prompt processing tok/s, generation tok/s,
memory footprint, and cached vs uncached speedup across model scales.
"""

from dataclasses import dataclass
import time
from typing import Any
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


@dataclass
class ModelInferenceBenchmarkResult:
    """Benchmark result for a single model configuration."""

    name: str
    parameter_count: int
    d_model: int
    num_layers: int
    num_heads: int
    prompt_tokens_per_sec: float
    generation_tokens_per_sec: float
    time_to_first_token_ms: float
    total_latency_sec: float
    cached_speedup_x: float
    estimated_memory_mb: float


class InferenceBenchmark:
    """
    Benchmark Suite measuring real-time inference performance across model scales.
    """

    @staticmethod
    def benchmark_model(
        name: str,
        vocab_size: int = 256,
        d_model: int = 16,
        num_heads: int = 2,
        num_layers: int = 1,
        max_new_tokens: int = 20,
        seed: int = 42,
    ) -> ModelInferenceBenchmarkResult:
        """
        Executes inference benchmark for a model scale configuration.
        """
        tokenizer = BPETokenizer(vocab_size=vocab_size)
        tokenizer.train(["Hello world NYSI inference benchmark dataset prompt."], vocab_size=vocab_size)

        model = TransformerLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            seed=seed,
        )
        model.eval()

        generator = TextGenerator(model, tokenizer)
        prompt = "Hello world NYSI inference"

        # 1. Warmup
        generator.generate(prompt, GenerationConfig(max_new_tokens=2, use_cache=True, seed=seed))

        # 2. Time-To-First-Token (TTFT) & Cached Generation Speed
        cfg_cached = GenerationConfig(max_new_tokens=max_new_tokens, use_cache=True, seed=seed)
        t0 = time.time()
        res_cached = generator.generate(prompt, cfg_cached)
        t1 = time.time()
        cached_elapsed = max(t1 - t0, 1e-6)

        # TTFT: single step latency
        t_ttft_0 = time.time()
        generator.generate(prompt, GenerationConfig(max_new_tokens=1, use_cache=True, seed=seed))
        ttft_ms = (time.time() - t_ttft_0) * 1000.0

        # Prompt Processing Throughput
        prompt_tok_sec = res_cached.prompt_token_count / max(ttft_ms / 1000.0, 1e-6)

        # 3. Uncached Generation Speed for Speedup Ratio
        cfg_uncached = GenerationConfig(max_new_tokens=max_new_tokens, use_cache=False, seed=seed)
        t0_u = time.time()
        generator.generate(prompt, cfg_uncached)
        uncached_elapsed = max(time.time() - t0_u, 1e-6)

        speedup_x = uncached_elapsed / cached_elapsed

        # Estimated RAM Footprint: parameters float64 (8 bytes) + activation tensors
        mem_mb = (model.parameter_count() * 8.0) / (1024.0 * 1024.0)

        return ModelInferenceBenchmarkResult(
            name=name,
            parameter_count=model.parameter_count(),
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            prompt_tokens_per_sec=prompt_tok_sec,
            generation_tokens_per_sec=res_cached.tokens_per_second,
            time_to_first_token_ms=ttft_ms,
            total_latency_sec=cached_elapsed,
            cached_speedup_x=speedup_x,
            estimated_memory_mb=mem_mb,
        )

    @classmethod
    def run_suite(cls) -> list[ModelInferenceBenchmarkResult]:
        """
        Runs complete benchmark suite across Tiny, Small, Medium, and Large model scales.
        """
        configs = [
            ("Tiny", 16, 2, 1),
            ("Small", 32, 4, 2),
            ("Medium", 64, 4, 4),
            ("Large", 128, 8, 4),
        ]
        results: list[ModelInferenceBenchmarkResult] = []
        for name, d_model, num_heads, num_layers in configs:
            res = cls.benchmark_model(name, d_model=d_model, num_heads=num_heads, num_layers=num_layers)
            results.append(res)
        return results

    @staticmethod
    def format_results_table(results: list[ModelInferenceBenchmarkResult]) -> str:
        """Formats benchmark results into markdown table."""
        lines = [
            "| Model | Parameters | $d_{\\text{model}}$ | Layers | Heads | Prompt Tok/s | Gen Tok/s | TTFT (ms) | Speedup (Cache) | Est RAM |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for r in results:
            lines.append(
                f"| **{r.name}** | {r.parameter_count:,} | {r.d_model} | {r.num_layers} | {r.num_heads} | "
                f"{r.prompt_tokens_per_sec:,.1f} | {r.generation_tokens_per_sec:,.1f} | {r.time_to_first_token_ms:.1f} ms | "
                f"{r.cached_speedup_x:.2f}x | {r.estimated_memory_mb:.2f} MB |"
            )
        return "\n".join(lines)
