"""
19P — RLAIF Preference Pair Generator (RLAIFPreferenceGenerator).
Converts candidate response pairs into pairwise (chosen, rejected) preference training examples.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.alignment.ai_feedback import AIFeedback, AIFeedbackGenerator


@dataclass
class RLAIFPair:
    prompt: str
    chosen: str
    rejected: str
    preference_margin: float
    chosen_score: float
    rejected_score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RLAIFPreferenceGenerator:
    """
    Generates deterministic pairwise preference examples from AI feedback scores.
    """

    @classmethod
    def generate_pair(
        cls,
        prompt: str,
        response_a: str,
        response_b: str,
        min_margin: float = 0.05,
        seed: int = 42,
    ) -> RLAIFPair | None:
        """
        Evaluates response_a and response_b, selects higher scoring candidate as chosen.
        Returns None if tie occurs (margin < min_margin).
        """
        fb_a = AIFeedbackGenerator.evaluate_response(prompt, response_a, seed=seed)
        fb_b = AIFeedbackGenerator.evaluate_response(prompt, response_b, seed=seed + 1)

        diff = fb_a.overall_score - fb_b.overall_score

        if abs(diff) < min_margin:
            return None  # Score tie, reject pair

        if diff > 0:
            chosen = response_a
            rejected = response_b
            margin = diff
            c_score = fb_a.overall_score
            r_score = fb_b.overall_score
            reason = f"Response A scored higher overall ({c_score:.4f} vs {r_score:.4f})"
        else:
            chosen = response_b
            rejected = response_a
            margin = -diff
            c_score = fb_b.overall_score
            r_score = fb_a.overall_score
            reason = f"Response B scored higher overall ({c_score:.4f} vs {r_score:.4f})"

        return RLAIFPair(
            prompt=prompt,
            chosen=chosen,
            rejected=rejected,
            preference_margin=round(margin, 4),
            chosen_score=c_score,
            rejected_score=r_score,
            reason=reason,
        )
