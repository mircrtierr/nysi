"""
19H — State Space Model Correctness & Causality Verifier (SSMCorrectnessVerifier).
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np


@dataclass
class SSMCorrectnessReport:
    step_sequence_equivalence: bool
    reset_state_valid: bool
    causality_valid: bool
    finite_output_valid: bool
    max_step_seq_diff: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SSMCorrectnessVerifier:
    """
    Verifies state recurrence, step vs sequence equivalence, reset-state, finite output, and strict causality.
    """

    @classmethod
    def verify_all(cls, ssm_model: Any, seq_len: int = 64) -> SSMCorrectnessReport:
        """Executes full suite of SSM correctness and causality verifications."""
        np.random.seed(42)
        d_m = getattr(ssm_model.config, "d_model", 16)
        u_seq = np.random.randn(1, seq_len, d_m)

        # 1. Step vs Sequence Equivalence
        y_seq = ssm_model.forward(u_seq)

        ssm_model.reset_state(batch_size=1)
        y_step = np.zeros_like(y_seq)
        for s in range(seq_len):
            y_step[:, s, :] = ssm_model.step(u_seq[:, s, :])

        max_diff = float(np.max(np.abs(y_seq - y_step)))
        equiv_pass = (max_diff < 1e-10)

        # 2. Reset State Correctness
        ssm_model.reset_state(batch_size=1)
        y_fresh = ssm_model.forward(u_seq)
        reset_pass = bool(np.allclose(y_seq, y_fresh, atol=1e-10))

        # 3. Causality Verification (Modifying token at position S-1 should NOT affect position 0..S-2)
        u_mod = u_seq.copy()
        u_mod[0, -1, :] += 100.0  # Heavy modification to last token
        y_mod = ssm_model.forward(u_mod)
        causal_pass = bool(np.allclose(y_seq[0, :-1, :], y_mod[0, :-1, :], atol=1e-10))

        # 4. Finite Output Check
        finite_pass = not (np.any(np.isnan(y_seq)) or np.any(np.isinf(y_seq)))

        return SSMCorrectnessReport(
            step_sequence_equivalence=equiv_pass,
            reset_state_valid=reset_pass,
            causality_valid=causal_pass,
            finite_output_valid=finite_pass,
            max_step_seq_diff=round(max_diff, 10),
        )
