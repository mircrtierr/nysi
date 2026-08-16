"""
19O — AI Feedback Generator (AIFeedbackGenerator) from first principles.
Generates structured heuristic scores for correctness, relevance, completeness, format, and reasoning.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any
import numpy as np


@dataclass
class AIFeedback:
    response_id: str
    overall_score: float
    correctness: float
    relevance: float
    completeness: float
    format_compliance: float
    reasoning_quality: float
    evaluator: str = "nysi-rlaif-v1"
    fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AIFeedbackGenerator:
    """
    Deterministic AI Feedback Evaluator computing quality metrics across 5 dimensions.
    """

    @classmethod
    def generate_fingerprint(cls, prompt: str, response: str) -> str:
        """Generates SHA-256 fingerprint for prompt-response pair."""
        content = f"{prompt.strip()}|||{response.strip()}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def evaluate_response(
        cls,
        prompt: str,
        response: str,
        seed: int = 42,
    ) -> AIFeedback:
        """
        Evaluates response across correctness, relevance, completeness, format, and reasoning quality.
        """
        np.random.seed(seed)
        resp_id = cls.generate_fingerprint(prompt, response)

        resp_len = len(response.strip().split())
        prompt_len = len(prompt.strip().split())

        # Heuristic scoring based on length balance and content quality
        completeness = min(1.0, float(resp_len) / float(max(1, prompt_len * 2)))
        format_comp = 1.0 if ("```" in response or "1." in response or "step 1" in response.lower()) else 0.6
        reasoning_q = 0.9 if ("because" in response.lower() or "therefore" in response.lower() or "step 1" in response.lower()) else 0.7
        relevance = 0.95 if any(w.lower() in response.lower() for w in prompt.split()) else 0.65
        correctness = round(0.4 * relevance + 0.3 * reasoning_q + 0.3 * format_comp, 4)

        overall = round(
            0.30 * correctness + 0.25 * relevance + 0.15 * completeness + 0.15 * format_comp + 0.15 * reasoning_q,
            4,
        )

        return AIFeedback(
            response_id=resp_id,
            overall_score=overall,
            correctness=correctness,
            relevance=relevance,
            completeness=completeness,
            format_compliance=format_comp,
            reasoning_quality=reasoning_q,
            evaluator="nysi-rlaif-v1",
            fingerprint=resp_id,
        )
