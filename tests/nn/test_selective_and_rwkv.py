"""
Unit tests for SelectiveStateSpace (Mamba) and RWKVInspiredRecurrence.
"""

import unittest
import numpy as np
from nysi.nn.rwkv_inspired import RWKVInspiredRecurrence
from nysi.nn.selective_ssm import SelectiveStateSpace
from nysi.nn.ssm_config import StateSpaceConfig


class TestSelectiveAndRWKV(unittest.TestCase):

    def test_selective_ssm_forward_and_reset(self) -> None:
        cfg = StateSpaceConfig(d_model=16, d_state=16)
        mamba = SelectiveStateSpace(cfg, seed=42)
        u_seq = np.random.randn(1, 8, 16)

        out1 = mamba.forward(u_seq)
        self.assertEqual(out1.shape, (1, 8, 16))

        mamba.reset_state(batch_size=1)
        out2 = mamba.forward(u_seq)
        np.testing.assert_allclose(out1, out2, atol=1e-10)

    def test_rwkv_recurrent_attention(self) -> None:
        cfg = StateSpaceConfig(d_model=16, d_state=16)
        rwkv = RWKVInspiredRecurrence(cfg, seed=42)
        u_seq = np.random.randn(1, 8, 16)

        out1 = rwkv.forward(u_seq)
        self.assertEqual(out1.shape, (1, 8, 16))

        rwkv.reset_state(batch_size=1)
        out2 = rwkv.forward(u_seq)
        np.testing.assert_allclose(out1, out2, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
