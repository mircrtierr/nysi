"""
19J & 19K — Symmetric INT8 / INT4 Expert Quantization Engine from first principles.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any, Tuple
import numpy as np


@dataclass
class QuantizedTensor:
    """
    Quantized Tensor storing integer array data, scale, bit width, and original shape.
    """

    qdata: np.ndarray
    scale: float
    bit_width: int  # 8 or 4
    original_shape: tuple[int, ...]

    def memory_bytes(self) -> int:
        """Calculates memory bytes used by quantized integer array and metadata."""
        if self.bit_width == 8:
            bytes_data = self.qdata.nbytes
        elif self.bit_width == 4:
            # INT4 packed 2 values per byte
            bytes_data = int(np.ceil(self.qdata.size / 2.0))
        else:
            bytes_data = self.qdata.nbytes
        return bytes_data + 8  # Plus scale float64 size


class SymmetricQuantizer:
    """
    Symmetric INT8 and INT4 tensor quantization and dequantization engine.
    """

    @classmethod
    def quantize(cls, tensor: np.ndarray, bit_width: int = 8) -> QuantizedTensor:
        """Symmetrically quantizes FP32 matrix to INT8 or INT4."""
        t = np.asarray(tensor, dtype=np.float64)
        max_val = float(np.max(np.abs(t)))

        if bit_width == 8:
            qmax = 127
            qmin = -128
        elif bit_width == 4:
            qmax = 7
            qmin = -8
        else:
            raise ValueError(f"Unsupported bit width {bit_width}. Must be 8 or 4.")

        if max_val == 0:
            scale = 1.0
            qdata = np.zeros(t.shape, dtype=np.int8)
        else:
            scale = max_val / float(qmax)
            qdata = np.clip(np.round(t / scale), qmin, qmax).astype(np.int8)

        return QuantizedTensor(
            qdata=qdata,
            scale=scale,
            bit_width=bit_width,
            original_shape=t.shape,
        )

    @classmethod
    def dequantize(cls, qtensor: QuantizedTensor) -> np.ndarray:
        """Dequantizes QuantizedTensor back to FP32 array."""
        return qtensor.qdata.astype(np.float64) * qtensor.scale

    @classmethod
    def compute_error(cls, fp32_tensor: np.ndarray, dequantized_tensor: np.ndarray) -> dict[str, float]:
        """Calculates max error, mean relative error, and SNR in dB."""
        ref = np.asarray(fp32_tensor, dtype=np.float64)
        approx = np.asarray(dequantized_tensor, dtype=np.float64)
        err = np.abs(ref - approx)

        max_err = float(np.max(err))
        mean_rel = float(np.mean(err / (np.abs(ref) + 1e-12)))

        sig_pwr = np.mean(ref ** 2)
        noise_pwr = np.mean(err ** 2) + 1e-12
        snr = float(10.0 * np.log10(sig_pwr / noise_pwr))

        return {
            "max_error": round(max_err, 6),
            "mean_relative_error": round(mean_rel, 6),
            "snr_db": round(snr, 2),
        }
