"""
Unit tests for SymmetricQuantizer, QuantizedTensor, and QuantizedMoE.
"""

import unittest
import numpy as np
from nysi.nn.expert_quantization import SymmetricQuantizer
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.quantized_moe import QuantizedMoE


class TestQuantizedMoE(unittest.TestCase):

    def test_symmetric_quantizer_int8_and_int4(self) -> None:
        arr = np.random.randn(8, 8)
        q8 = SymmetricQuantizer.quantize(arr, bit_width=8)
        deq8 = SymmetricQuantizer.dequantize(q8)
        err8 = SymmetricQuantizer.compute_error(arr, deq8)

        self.assertLess(err8["max_error"], 0.05)
        self.assertGreater(err8["snr_db"], 30.0)

        q4 = SymmetricQuantizer.quantize(arr, bit_width=4)
        deq4 = SymmetricQuantizer.dequantize(q4)
        err4 = SymmetricQuantizer.compute_error(arr, deq4)
        self.assertLess(q4.memory_bytes(), q8.memory_bytes())

    def test_quantized_moe_forward_pass(self) -> None:
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(1, 4, 16)

        out_fp32 = moe.forward(x)

        q8_moe = QuantizedMoE(moe, bit_width=8)
        out_q8 = q8_moe.forward(x)

        self.assertEqual(out_q8.shape, (1, 4, 16))
        self.assertLess(q8_moe.memory_bytes(), moe.parameter_count() * 8)


if __name__ == "__main__":
    unittest.main()
