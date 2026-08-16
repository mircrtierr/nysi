"""
16M — Reasoning SFT Dataset Format Converter.
"""

from typing import Any
from nysi.alignment.data import Message
from nysi.reasoning.reasoning_tasks import ReasoningTaskExample


class ReasoningFormat:
    FORMAT_A = "step_by_step"  # Problem -> Step-by-step reasoning -> Answer
    FORMAT_B = "concise"       # Problem -> Concise reasoning -> Answer
    FORMAT_C = "answer_only"   # Problem -> Answer only


class ReasoningSFTDataset:
    """
    Converts ReasoningTaskExample instances into Phase 10 SFT message datasets.
    """

    @classmethod
    def convert_to_sft(
        cls,
        example: ReasoningTaskExample,
        format_type: str = ReasoningFormat.FORMAT_A,
        system_prompt: str = "You are NYSI, a mathematical reasoning AI assistant.",
    ) -> list[Message]:
        """Converts reasoning example into list of alignment Messages."""
        user_msg = Message(role="user", content=example.problem)

        if format_type == ReasoningFormat.FORMAT_A:
            steps_text = "\n".join(example.reasoning_steps)
            assistant_content = f"{steps_text}\nFinal Answer: {example.final_answer}"
        elif format_type == ReasoningFormat.FORMAT_B:
            assistant_content = f"Reasoning: {example.reasoning_steps[-1]}\nAnswer: {example.final_answer}"
        else:  # FORMAT_C
            assistant_content = f"Answer: {example.final_answer}"

        assistant_msg = Message(role="assistant", content=assistant_content)

        return [
            Message(role="system", content=system_prompt),
            user_msg,
            assistant_msg,
        ]
