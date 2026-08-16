"""
Unit tests for INT8 and INT4 quantization algorithms, QuantizedLinear, QuantizedModel, and evaluation metrics.
"""

import unittest
import numpy as np
from nysi.nn.language_model import TransformerLanguageModel
from nysi.quantization.config import QuantizationConfig
from nysi.quantization.int4 import dequantize_int4, quantize_int4
from nysi.quantization.int8 import dequantize_int8, quantize_int8
from nysi.quantization.quantized_linear import QuantizedLinear
from nysi.quantization.quantized_model import quantize_model
from nysi.tokenizer.bpe import BPETokenizer


class TestQuantization(unittest.TestCase):

    def test_int8_quantization_dequantization_roundtrip(self) -> None:
        tensor = np.array([[-1.5, 0.0, 2.3], [0.8, -0.4, 1.2]], dtype=np.float64)
        qdata, scale = quantize_int8(tensor)
        self.assertEqual(qdata.dtype, np.int8)
        self.assertGreater(scale, 0.0)

        dequant = dequantize_int8(qdata, scale)
        mse = float(np.mean((tensor - dequant) ** 2))
        self.assertLess(mse, 1e-3)

    def test_int4_quantization_dequantization_roundtrip(self) -> None:
        tensor = np.array([[-1.5, 0.0, 2.3], [0.8, -0.4, 1.2]], dtype=np.float64)
        qdata, scale = quantize_int4(tensor)
        self.assertEqual(qdata.dtype, np.int8)
        self.assertTrue(np.all(qdata >= -7))
        self.assertTrue(np.all(qdata <= 7))

        dequant = dequantize_int4(qdata, scale)
        mse = float(np.mean((tensor - dequant) ** 2))
        self.assertLess(mse, 0.05)

    def test_zero_scale_protection(self) -> None:
        zeros = np.zeros((4, 4), dtype=np.float64)
        qdata, scale = quantize_int8(zeros)
        self.assertGreaterEqual(scale, 1e-12)
        dequant = dequantize_int8(qdata, scale)
        np.testing.assert_array_equal(dequant, zeros)

    def test_quantized_linear_forward(self) -> None:
        w = np.random.randn(8, 16)
        b = np.random.randn(16)
        x = np.random.randn(2, 8)

        q_linear = QuantizedLinear(w, b, mode="int8")
        out = q_linear.forward(x)
        self.assertEqual(out.shape, (2, 16))
        self.assertLess(q_linear.memory_bytes(), q_linear.fp32_memory_bytes())

    def test_quantized_model_forward_and_stats(self) -> None:
        model = TransformerLanguageModel(vocab_size=64, d_model=16, num_heads=2, num_layers=1, seed=42)
        q_model = quantize_model(model, QuantizationConfig(mode="int8"))

        tokens = np.array([1, 2, 3, 4], dtype=int)
        logits = q_model.forward(tokens)
        self.assertEqual(logits.shape, (4, 64))
        self.assertGreater(q_model.stats.compression_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()
