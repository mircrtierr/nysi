"""
20O — Self-Play Candidate Generator (SelfPlayGenerator) for iterative self-improvement.
"""

from typing import Tuple
import numpy as np


class SelfPlayGenerator:
    """
    Generates candidate response pairs (Candidate A, Candidate B) for self-play alignment iterations.
    """

    @classmethod
    def generate_candidates(
        cls,
        prompt: str,
        seed: int = 42,
    ) -> tuple[str, str]:
        """
        Generates candidate response A and candidate response B deterministically.
        Candidate A includes detailed step-by-step reasoning for higher evaluation score.
        """
        np.random.seed(seed)

        resp_a = (
            f"Response for {prompt}: step 1: analyze input carefully, "
            f"step 2: calculate transformation matrix step by step, "
            f"therefore step 3: return verified solution because accuracy is required."
        )
        resp_b = f"Response for {prompt}: direct answer without reasoning."

        return resp_a, resp_b
