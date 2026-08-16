"""
Inference & Generation Quality Evaluator tracking objective text generation statistics:
throughput, latency, EOS termination rate, repetition rate, and unique token ratio.
"""

from dataclasses import dataclass
import time
from typing import Any, Sequence
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator


@dataclass
class GenerationMetrics:
    """
    Objective text generation quality and efficiency metrics.

    Note: These metrics measure mechanical generation throughput, repetition, and termination behavior.
    They do NOT measure human-perceived conversational intelligence or alignment quality.
    """

    total_prompts: int
    total_prompt_tokens: int
    total_generated_tokens: int
    tokens_per_second: float
    average_latency_sec: float
    eos_termination_rate: float
    repetition_rate: float
    unique_token_ratio: float
    average_response_length: float


def evaluate_generation_dataset(
    generator: TextGenerator,
    prompts: list[str],
    config: GenerationConfig | None = None,
) -> GenerationMetrics:
    """
    Evaluates objective generation metrics across prompt dataset.
    """
    if not prompts:
        raise ValueError("Prompts list cannot be empty.")

    if config is None:
        config = GenerationConfig(max_new_tokens=32, temperature=0.7, do_sample=True)

    total_prompt_tokens = 0
    total_gen_tokens = 0
    total_latency = 0.0
    eos_count = 0
    total_repeated_tokens = 0
    all_generated_tokens: list[int] = []

    for prompt in prompts:
        t0 = time.time()
        res = generator.generate(prompt=prompt, config=config)
        elapsed = time.time() - t0

        total_latency += elapsed
        total_prompt_tokens += res.prompt_token_count
        total_gen_tokens += res.generated_token_count

        if res.finish_reason == "eos":
            eos_count += 1

        all_generated_tokens.extend(res.generated_tokens)

        if len(res.generated_tokens) > 1:
            uniq = len(set(res.generated_tokens))
            total_repeated_tokens += (len(res.generated_tokens) - uniq)

    n_prompts = max(len(prompts), 1)
    tok_sec = float(total_gen_tokens) / max(total_latency, 1e-6)
    avg_latency = float(total_latency) / n_prompts
    eos_rate = float(eos_count) / n_prompts
    rep_rate = float(total_repeated_tokens) / max(total_gen_tokens, 1)
    uniq_ratio = float(len(set(all_generated_tokens))) / max(len(all_generated_tokens), 1)
    avg_len = float(total_gen_tokens) / n_prompts

    return GenerationMetrics(
        total_prompts=n_prompts,
        total_prompt_tokens=total_prompt_tokens,
        total_generated_tokens=total_gen_tokens,
        tokens_per_second=tok_sec,
        average_latency_sec=avg_latency,
        eos_termination_rate=eos_rate,
        repetition_rate=rep_rate,
        unique_token_ratio=uniq_ratio,
        average_response_length=avg_len,
    )
