"""
19M — MoE Quantization Memory, Compression Ratio & Error Analysis Engine.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np
from nysi.nn.expert_quantization import SymmetricQuantizer
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.quantized_moe import QuantizedMoE


@dataclass
class MoEQuantizationReport:
    precision: str
    parameter_memory_bytes: int
    compression_ratio: float
    max_output_error: float
    snr_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MoEQuantizationAnalyzer:
    """
    Analyzes FP32, INT8, and INT4 MoE parameter memory, compression ratios, and output errors.
    """

    @classmethod
    def analyze_moe(
        cls,
        moe_layer: SparseMoELayer,
        sample_input: np.ndarray,
    ) -> list[MoEQuantizationReport]:
        """Runs quantization analysis across FP32, INT8, and INT4 MoE layers."""
        x = np.asarray(sample_input, dtype=np.float64)
        out_fp32 = moe_layer.forward(x)
        fp32_bytes = moe_layer.parameter_count() * 8  # float64

        q8_moe = QuantizedMoE(moe_layer, bit_width=8)
        out_q8 = q8_moe.forward(x)
        q8_bytes = q8_moe.memory_bytes()
        err8 = SymmetricQuantizer.compute_error(out_fp32, out_q8)

        q4_moe = QuantizedMoE(moe_layer, bit_width=4)
        out_q4 = q4_moe.forward(x)
        q4_bytes = q4_moe.memory_bytes()
        err4 = SymmetricQuantizer.compute_error(out_fp32, out_q4)

        reports = [
            MoEQuantizationReport(
                precision="FP32 Baseline",
                parameter_memory_bytes=fp32_bytes,
                compression_ratio=1.0,
                max_output_error=0.0,
                snr_db=100.0,
            ),
            MoEQuantizationReport(
                precision="INT8 Quantized",
                parameter_memory_bytes=q8_bytes,
                compression_ratio=round(float(fp32_bytes) / float(max(1, q8_bytes)), 2),
                max_output_error=err8["max_error"],
                snr_db=err8["snr_db"],
            ),
            MoEQuantizationReport(
                precision="INT4 Quantized",
                parameter_memory_bytes=q4_bytes,
                compression_ratio=round(float(fp32_bytes) / float(max(1, q4_bytes)), 2),
                max_output_error=err4["max_error"],
                snr_db=err4["snr_db"],
            ),
        ]

        return reports
