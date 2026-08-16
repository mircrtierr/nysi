"""
Unit tests for StateSpaceConfig, StateSpaceModel, and SSMCorrectnessVerifier.
"""

import unittest
import numpy as np
from nysi.nn.ssm_config import StateSpaceConfig
from nysi.nn.state_space import StateSpaceModel
from nysi.research.ssm_correctness import SSMCorrectnessVerifier


class TestSSM(unittest.TestCase):

    def test_config_validation(self) -> None:
        cfg = StateSpaceConfig(d_model=16, d_state=16, d_in=16, d_out=16)
        self.assertEqual(cfg.d_model, 16)
        with self.assertRaises(ValueError):
            StateSpaceConfig(d_model=-1)

    def test_ssm_step_and_sequence(self) -> None:
        cfg = StateSpaceConfig(d_model=16, d_state=16, d_in=16, d_out=16)
        ssm = StateSpaceModel(cfg, seed=42)
        u_seq = np.random.randn(1, 10, 16)

        y_seq = ssm.forward(u_seq)
        self.assertEqual(y_seq.shape, (1, 10, 16))

        rep = SSMCorrectnessVerifier.verify_all(ssm, seq_len=10)
        self.assertTrue(rep.step_sequence_equivalence)
        self.assertTrue(rep.causality_valid)


if __name__ == "__main__":
    unittest.main()
