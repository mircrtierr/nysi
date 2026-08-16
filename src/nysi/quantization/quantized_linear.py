"""
Quantized Linear Layer wrapping quantized integer weights and FP32 bias.
"""

from typing import Any
import numpy as np
from nysi.nn.layers import Layer
from nysi.quantization.int4 import dequantize_int4, quantize_int4
from nysi.quantization.int8 import dequantize_int8, quantize_int8


class QuantizedLinear(Layer):
    """
    Quantized Linear Layer replacing FP32 Linear matrix multiplication with dequantized integer arithmetic.
    """

    def __init__(
        self,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        mode: str = "int8",
    ) -> None:
        super().__init__()
        self.mode = mode
        self.raw_shape = weight.shape

        if mode == "int8":
            self.weight_q, self.scale = quantize_int8(weight)
        elif mode == "int4":
            self.weight_q, self.scale = quantize_int4(weight)
        else:
            raise ValueError(f"Unsupported quantization mode '{mode}'")

        self.bias = bias.copy() if bias is not None else None

    def dequantize_weight(self) -> np.ndarray:
        """Dequantizes integer weight matrix to FP64 array."""
        if self.mode == "int8":
            return dequantize_int8(self.weight_q, self.scale)
        return dequantize_int4(self.weight_q, self.scale)

    def forward(self, input_data: Any) -> np.ndarray:
        """
        Forward pass dequantizing weights and performing matrix multiplication.
        """
        x = np.asarray(input_data, dtype=np.float64)
        w_hat = self.dequantize_weight()

        out = np.matmul(x, w_hat)
        if self.bias is not None:
            out += self.bias

        return out

    def backward(self, grad_output: Any) -> np.ndarray:
        """Inference-only layer raises Error on backward attempt."""
        raise NotImplementedError("QuantizedLinear layers are intended for inference only.")

    def memory_bytes(self) -> int:
        """Returns the byte size of quantized integer weights + scale + bias."""
        # 1 byte per int8 element for int8, 0.5 bytes for int4 (theoretical)
        bytes_w = self.weight_q.nbytes if self.mode == "int8" else max(1, self.weight_q.nbytes // 2)
        bytes_scale = 8  # float64
        bytes_bias = self.bias.nbytes if self.bias is not None else 0
        return bytes_w + bytes_scale + bytes_bias

    def fp32_memory_bytes(self) -> int:
        """Returns byte size of equivalent unquantized FP32 weights + bias."""
        bytes_w = self.weight_q.size * 4
        bytes_bias = self.bias.size * 4 if self.bias is not None else 0
        return bytes_w + bytes_bias
