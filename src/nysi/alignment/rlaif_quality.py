"""
19Q — RLAIF Data Quality Filter and Validation Engine (RLAIFQualityFilter).
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.alignment.rlaif_dataset import RLAIFPair


@dataclass
class QualityReport:
    total_pairs: int
    passed_pairs: int
    rejected_pairs: int
    rejection_rate_pct: float
    quality_status: str  # PASS, WARN, REJECT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RLAIFQualityFilter:
    """
    Validates RLAIF preference pairs against quality rules and filters out malformed pairs.
    """

    @classmethod
    def filter_pairs(
        cls,
        pairs: list[RLAIFPair],
        min_margin: float = 0.05,
        max_length_imbalance: float = 0.90,
    ) -> tuple[list[RLAIFPair], QualityReport]:
        """Filters preference pairs and returns valid pairs along with QualityReport."""
        valid_pairs: list[RLAIFPair] = []
        seen_prompts: set[str] = set()

        total = len(pairs)
        rejected = 0

        for pair in pairs:
            if not pair.prompt.strip() or not pair.chosen.strip() or not pair.rejected.strip():
                rejected += 1
                continue

            if pair.chosen.strip() == pair.rejected.strip():
                rejected += 1
                continue

            if pair.prompt in seen_prompts:
                rejected += 1
                continue

            if pair.preference_margin < min_margin:
                rejected += 1
                continue

            len_c = len(pair.chosen.split())
            len_r = len(pair.rejected.split())
            max_l = max(len_c, len_r)
            if max_l > 0 and (abs(len_c - len_r) / float(max_l)) > max_length_imbalance:
                rejected += 1
                continue

            seen_prompts.add(pair.prompt)
            valid_pairs.append(pair)

        passed = len(valid_pairs)
        rej_rate = float(rejected) / float(max(1, total)) * 100.0

        if rej_rate < 15.0:
            status = "PASS"
        elif rej_rate < 35.0:
            status = "WARN"
        else:
            status = "REJECT"

        report = QualityReport(
            total_pairs=total,
            passed_pairs=passed,
            rejected_pairs=rejected,
            rejection_rate_pct=round(rej_rate, 2),
            quality_status=status,
        )

        return valid_pairs, report
