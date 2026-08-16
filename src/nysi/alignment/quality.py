"""
Instruction Data Quality Filter and Rejection Tracking.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Any
from nysi.alignment.data import Conversation, InstructionExample


@dataclass
class QualityReport:
    """Statistics report from InstructionQualityFilter execution."""

    total_examples: int = 0
    accepted: int = 0
    rejected: int = 0
    empty: int = 0
    too_long: int = 0
    invalid: int = 0
    duplicate: int = 0
    breakdown: dict[str, int] = field(default_factory=dict)


class InstructionQualityFilter:
    """
    Deterministic Quality Filter rejecting empty, duplicate, malformed, or excessively long
    instruction examples and conversations.
    """

    def __init__(
        self,
        min_content_length: int = 5,
        max_content_length: int = 20000,
        reject_duplicates: bool = True,
    ) -> None:
        self.min_content_length = min_content_length
        self.max_content_length = max_content_length
        self.reject_duplicates = reject_duplicates
        self.seen_prompt_hashes: set[str] = set()
        self.seen_pair_hashes: set[str] = set()

    def reset(self) -> None:
        """Resets deduplication hash stores."""
        self.seen_prompt_hashes.clear()
        self.seen_pair_hashes.clear()

    def evaluate_conversation(self, conv: Conversation) -> tuple[bool, str]:
        """
        Evaluates a Conversation object against quality criteria.
        Returns (accepted: bool, reason: str).
        """
        if not conv.messages:
            return False, "REJECTED_EMPTY_CONVERSATION"

        has_user = False
        has_assistant = False

        prompt_str = ""
        full_str = ""

        for msg in conv.messages:
            if msg.is_empty():
                return False, "REJECTED_EMPTY_MESSAGE"
            if len(msg.content) < self.min_content_length:
                return False, "REJECTED_TOO_SHORT_MESSAGE"
            if len(msg.content) > self.max_content_length:
                return False, "REJECTED_TOO_LONG_MESSAGE"

            if msg.role == "user":
                has_user = True
                prompt_str += msg.content
            elif msg.role == "assistant":
                has_assistant = True

            full_str += f"{msg.role}:{msg.content}\n"

        if not has_user or not has_assistant:
            return False, "REJECTED_MISSING_ROLE"

        if self.reject_duplicates:
            prompt_hash = hashlib.sha256(prompt_str.encode("utf-8")).hexdigest()
            pair_hash = hashlib.sha256(full_str.encode("utf-8")).hexdigest()

            if pair_hash in self.seen_pair_hashes:
                return False, "REJECTED_DUPLICATE_PAIR"
            if prompt_hash in self.seen_prompt_hashes:
                return False, "REJECTED_DUPLICATE_PROMPT"

            self.seen_prompt_hashes.add(prompt_hash)
            self.seen_pair_hashes.add(pair_hash)

        return True, "ACCEPTED"

    def filter_conversations(self, conversations: list[Conversation]) -> tuple[list[Conversation], QualityReport]:
        """Filters a list of Conversation objects and returns filtered list + QualityReport."""
        report = QualityReport(total_examples=len(conversations))
        accepted_list: list[Conversation] = []

        for conv in conversations:
            ok, reason = self.evaluate_conversation(conv)
            report.breakdown[reason] = report.breakdown.get(reason, 0) + 1

            if ok:
                accepted_list.append(conv)
                report.accepted += 1
            else:
                report.rejected += 1
                if "EMPTY" in reason:
                    report.empty += 1
                elif "TOO_LONG" in reason or "TOO_SHORT" in reason:
                    report.too_long += 1
                elif "DUPLICATE" in reason:
                    report.duplicate += 1
                else:
                    report.invalid += 1

        return accepted_list, report
