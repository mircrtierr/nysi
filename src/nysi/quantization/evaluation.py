"""
Quantization Evaluation Metrics comparing FP32 vs INT8/INT4 Model Memory, Speed, and Errors.
"""

from dataclasses import dataclass
import time
from typing import Any, Sequence
import numpy as np
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.quantization.quantized_model import QuantizedModel


@dataclass
class QuantizationEvaluation:
    """Detailed evaluation report comparing unquantized FP32 model vs QuantizedModel."""

    mode: str
    fp32_memory_bytes: int
    quantized_memory_bytes: int
    compression_ratio: float
    weight_mse_error: float
    weight_max_error: float
    fp32_tok_per_sec: float
    quant_tok_per_sec: float
    speedup_ratio: float


def evaluate_quantized_model(
    fp32_model: TransformerLanguageModel,
    quant_model: QuantizedModel,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int = 15,
) -> QuantizationEvaluation:
    """
    Evaluates parameter memory reduction, quantization error, and throughput comparison.
    """
    cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, seed=42)

    gen_fp32 = TextGenerator(fp32_model, tokenizer)
    gen_quant = TextGenerator(quant_model, tokenizer)

    # 1. FP32 Speed
    fp32_tokens = 0
    t0 = time.time()
    for p in prompts:
        res = gen_fp32.generate(p, config=cfg)
        fp32_tokens += res.generated_token_count
    fp32_time = time.time() - t0
    fp32_speed = fp32_tokens / max(fp32_time, 1e-6)

    # 2. Quantized Speed
    quant_tokens = 0
    t1 = time.time()
    for p in prompts:
        res = gen_quant.generate(p, config=cfg)
        quant_tokens += res.generated_token_count
    quant_time = time.time() - t1
    quant_speed = quant_tokens / max(quant_time, 1e-6)

    stats = quant_model.stats

    return QuantizationEvaluation(
        mode=quant_model.config.mode,
        fp32_memory_bytes=stats.fp32_memory_bytes,
        quantized_memory_bytes=stats.quantized_memory_bytes,
        compression_ratio=stats.compression_ratio,
        weight_mse_error=stats.weight_mse_error,
        weight_max_error=stats.weight_max_abs_error,
        fp32_tok_per_sec=fp32_speed,
        quant_tok_per_sec=quant_speed,
        speedup_ratio=quant_speed / max(fp32_speed, 1e-6),
    )
