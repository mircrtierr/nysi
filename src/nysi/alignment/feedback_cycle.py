"""
20P — Feedback Cycle Pipeline (FeedbackCyclePipeline).
Pipeline: User Prompt -> Generate Candidates -> AI Feedback -> Preference Pair -> Quality Filter -> Dataset Expansion.
"""

from typing import List, Tuple
from nysi.alignment.rlaif_dataset import RLAIFPair, RLAIFPreferenceGenerator
from nysi.alignment.rlaif_quality import QualityReport, RLAIFQualityFilter
from nysi.alignment.self_play import SelfPlayGenerator


class FeedbackCyclePipeline:
    """
    Executes an end-to-end feedback cycle from user prompts to verified preference dataset expansion.
    """

    @classmethod
    def run_cycle(
        cls,
        prompts: list[str],
        seed: int = 42,
    ) -> tuple[list[RLAIFPair], QualityReport]:
        """
        Executes feedback cycle across prompts.
        """
        candidate_pairs: list[RLAIFPair] = []

        for idx, prompt in enumerate(prompts):
            resp_a, resp_b = SelfPlayGenerator.generate_candidates(prompt, seed=seed + idx)
            pair = RLAIFPreferenceGenerator.generate_pair(prompt, resp_a, resp_b, seed=seed + idx)
            if pair is not None:
                candidate_pairs.append(pair)

        valid_pairs, report = RLAIFQualityFilter.filter_pairs(candidate_pairs)
        return valid_pairs, report
