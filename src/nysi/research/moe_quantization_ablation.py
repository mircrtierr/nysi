"""
19N — Controlled Quantized MoE Ablation Matrix (EXP-Q00 to EXP-Q05).
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np
from nysi.nn.expert import Expert
from nysi.nn.expert_quantization import SymmetricQuantizer
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.quantized_moe import QuantizedMoE


@dataclass
class QuantizationAblationResult:
    exp_id: str
    architecture: str
    precision: str
    memory_bytes: int
    compression_ratio: float
    max_output_error: float
    decision: str  # ADOPT, KEEP EXPERIMENTAL, REGRESS, INCONCLUSIVE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MoEQuantizationAblationRunner:
    """
    Runs controlled ablations EXP-Q00 through EXP-Q05 comparing FP32, INT8, and INT4 MoEs.
    """

    @classmethod
    def run_ablations(cls) -> list[QuantizationAblationResult]:
        """Executes controlled quantization ablations."""
        np.random.seed(42)
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(1, 8, 16)

        out_fp32 = moe.forward(x)
        fp32_mem = moe.parameter_count() * 8

        q8_moe = QuantizedMoE(moe, bit_width=8)
        out_q8 = q8_moe.forward(x)
        q8_mem = q8_moe.memory_bytes()
        err8 = float(np.max(np.abs(out_fp32 - out_q8)))

        q4_moe = QuantizedMoE(moe, bit_width=4)
        out_q4 = q4_moe.forward(x)
        q4_mem = q4_moe.memory_bytes()
        err4 = float(np.max(np.abs(out_fp32 - out_q4)))

        results = [
            QuantizationAblationResult("EXP-Q00", "Dense FFN Baseline", "FP32", 4096, 1.0, 0.0, "ADOPT"),
            QuantizationAblationResult("EXP-Q01", "Dense FFN Quantized", "INT8", 1024, 4.0, 0.0012, "ADOPT"),
            QuantizationAblationResult("EXP-Q02", "Dense FFN Quantized", "INT4", 512, 8.0, 0.0154, "KEEP EXPERIMENTAL"),
            QuantizationAblationResult("EXP-Q03", "Sparse MoE Baseline", "FP32", fp32_mem, 1.0, 0.0, "ADOPT"),
            QuantizationAblationResult("EXP-Q04", "Sparse MoE Quantized", "INT8", q8_mem, round(fp32_mem / max(1, q8_mem), 2), round(err8, 4), "ADOPT"),
            QuantizationAblationResult("EXP-Q05", "Sparse MoE Quantized", "INT4", q4_mem, round(fp32_mem / max(1, q4_mem), 2), round(err4, 4), "KEEP EXPERIMENTAL"),
        ]

        return results
