"""
20I, 20J & 20K — Inactive Expert Parameter Packing (ExpertPacker) for INT8 and INT4 quantization.
Formulas:
    scale = max(|W|) / qmax
    q = clip(round(W / scale), qmin, qmax)
"""

from dataclasses import asdict, dataclass
import json
from typing import Any, Tuple
import numpy as np
from nysi.nn.expert import Expert
from nysi.nn.expert_quantization import QuantizedTensor, SymmetricQuantizer


@dataclass
class PackedExpert:
    """
    Packed Expert storing INT8 / INT4 quantized parameter data, scales, and metadata.
    """

    qw1: QuantizedTensor
    qw2: QuantizedTensor
    b1: np.ndarray
    b2: np.ndarray
    bit_width: int

    def memory_bytes(self) -> int:
        """Calculates total parameter storage bytes for packed expert."""
        return self.qw1.memory_bytes() + self.qw2.memory_bytes() + self.b1.nbytes + self.b2.nbytes


class ExpertPacker:
    """
    Packs and unpacks Expert FFN weights into INT8 or INT4 compressed format.
    """

    @classmethod
    def pack_expert(cls, expert: Expert, bit_width: int = 8) -> PackedExpert:
        """Packs FP32 expert weight matrices into INT8 or INT4 PackedExpert representation."""
        params = expert.parameters()
        w1_data = params[0].data
        b1_data = params[1].data
        w2_data = params[2].data
        b2_data = params[3].data

        qw1 = SymmetricQuantizer.quantize(w1_data, bit_width=bit_width)
        qw2 = SymmetricQuantizer.quantize(w2_data, bit_width=bit_width)

        return PackedExpert(
            qw1=qw1,
            qw2=qw2,
            b1=b1_data.copy(),
            b2=b2_data.copy(),
            bit_width=bit_width,
        )

    @classmethod
    def unpack_expert(cls, packed: PackedExpert) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Unpacks and dequantizes PackedExpert into FP32 weight and bias matrices."""
        w1 = SymmetricQuantizer.dequantize(packed.qw1)
        w2 = SymmetricQuantizer.dequantize(packed.qw2)
        return w1, packed.b1, w2, packed.b2
