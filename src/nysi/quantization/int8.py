"""
Symmetric INT8 Linear Quantization and Dequantization Functions.
"""

import numpy as np


def quantize_int8(tensor: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Quantizes a floating-point tensor to symmetric INT8 representation.

    Formula:
        s = max(|W|) / 127
        W_q = clip(round(W / s), -127, 127)

    Returns:
        (quantized_int8_array, scale_factor)
    """
    arr = np.asarray(tensor, dtype=np.float64)
    max_val = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    scale = max(max_val / 127.0, 1e-12)

    qdata = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return qdata, scale


def dequantize_int8(qdata: np.ndarray, scale: float) -> np.ndarray:
    """
    Dequantizes an INT8 array back to float64 representation.

    Formula:
        W_hat = scale * W_q
    """
    return qdata.astype(np.float64) * scale
