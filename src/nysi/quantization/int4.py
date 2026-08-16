"""
Symmetric INT4 Linear Quantization and Dequantization Functions.
"""

import numpy as np


def quantize_int4(tensor: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Quantizes a floating-point tensor to symmetric INT4 representation (stored in int8 container).

    Formula:
        s = max(|W|) / 7.0
        W_q = clip(round(W / s), -7, 7)

    Returns:
        (quantized_int4_array, scale_factor)
    """
    arr = np.asarray(tensor, dtype=np.float64)
    max_val = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    scale = max(max_val / 7.0, 1e-12)

    qdata = np.clip(np.round(arr / scale), -7, 7).astype(np.int8)
    return qdata, scale


def dequantize_int4(qdata: np.ndarray, scale: float) -> np.ndarray:
    """
    Dequantizes an INT4 array back to float64 representation.

    Formula:
        W_hat = scale * W_q
    """
    return qdata.astype(np.float64) * scale
