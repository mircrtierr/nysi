"""
18I — Educational Mixed-Precision Numerical Simulation Subsystem.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np


@dataclass
class PrecisionReport:
    precision_format: str
    max_absolute_error: float
    mean_relative_error: float
    overflow_count: int
    underflow_count: int
    snr_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PrecisionEvaluator:
    """
    Numerically evaluates quantization error, overflow, underflow, and SNR
    when simulating FP16, BF16, and INT8 casting against FP32 reference.
    """

    @classmethod
    def cast_fp16(cls, tensor: np.ndarray) -> np.ndarray:
        """Simulates FP16 half-precision casting."""
        t = np.asarray(tensor, dtype=np.float32)
        return t.astype(np.float16).astype(np.float32)

    @classmethod
    def cast_bf16(cls, tensor: np.ndarray) -> np.ndarray:
        """Simulates BF16 bfloat16 (truncate 16 mantissa bits) casting."""
        t = np.asarray(tensor, dtype=np.float32)
        # Truncate lower 16 bits of FP32 mantissa
        view = t.view(np.uint32)
        bf16_view = view & 0xFFFF0000
        return bf16_view.view(np.float32)

    @classmethod
    def cast_int8(cls, tensor: np.ndarray) -> np.ndarray:
        """Simulates INT8 symmetric quantization casting."""
        t = np.asarray(tensor, dtype=np.float32)
        max_val = np.max(np.abs(t))
        if max_val == 0:
            return np.zeros_like(t)

        scale = 127.0 / max_val
        q_int8 = np.clip(np.round(t * scale), -128, 127).astype(np.int8)
        return (q_int8.astype(np.float32)) / scale

    @classmethod
    def evaluate_format(cls, ref_fp32: np.ndarray, format_type: str = "FP16") -> PrecisionReport:
        """Evaluates numerical precision error against FP32 reference tensor."""
        ref = np.asarray(ref_fp32, dtype=np.float64)

        if format_type == "FP16":
            sim = cls.cast_fp16(ref)
        elif format_type == "BF16":
            sim = cls.cast_bf16(ref)
        elif format_type == "INT8":
            sim = cls.cast_int8(ref)
        else:
            sim = ref

        abs_err = np.abs(ref - sim)
        max_abs = float(np.max(abs_err))
        mean_rel = float(np.mean(abs_err / (np.abs(ref) + 1e-12)))

        # Signal-to-Noise Ratio (SNR) in dB
        signal_pwr = np.mean(ref ** 2)
        noise_pwr = np.mean(abs_err ** 2) + 1e-12
        snr = float(10.0 * np.log10(signal_pwr / noise_pwr))

        overflows = int(np.sum(np.isinf(sim)))
        underflows = int(np.sum((sim == 0) & (ref != 0)))

        return PrecisionReport(
            precision_format=format_type,
            max_absolute_error=round(max_abs, 6),
            mean_relative_error=round(mean_rel, 6),
            overflow_count=overflows,
            underflow_count=underflows,
            snr_db=round(snr, 2),
        )
