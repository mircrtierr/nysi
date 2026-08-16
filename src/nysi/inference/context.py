"""
Context Window Manager enforcing maximum context lengths, headroom reservation,
and truncation policies (truncate_oldest, truncate_middle, reject).
"""

from typing import Any
from nysi.alignment.data import Message


class ContextOverflowError(ValueError):
    """Exception raised when conversation context exceeds max_context_length under reject policy."""
    pass


class ContextManager:
    """
    Manages conversational context windows:
    Enforces sequence limits, reserves token generation headroom, and applies truncation policies.
    """

    def __init__(
        self,
        max_context_length: int = 512,
        reserve_headroom: int = 128,
        truncation_policy: str = "truncate_oldest",
        preserve_system_message: bool = True,
    ) -> None:
        if max_context_length <= 0:
            raise ValueError(f"max_context_length must be positive, got {max_context_length}")
        if reserve_headroom < 0:
            raise ValueError(f"reserve_headroom must be non-negative, got {reserve_headroom}")
        if reserve_headroom >= max_context_length:
            raise ValueError(
                f"reserve_headroom ({reserve_headroom}) must be strictly smaller than max_context_length ({max_context_length})"
            )

        valid_policies = ("truncate_oldest", "truncate_middle", "reject")
        if truncation_policy not in valid_policies:
            raise ValueError(f"truncation_policy must be one of {valid_policies}, got {truncation_policy}")

        self.max_context_length = max_context_length
        self.reserve_headroom = reserve_headroom
        self.max_prompt_length = max_context_length - reserve_headroom
        self.truncation_policy = truncation_policy
        self.preserve_system_message = preserve_system_message

    def truncate_messages(
        self,
        messages: list[Message],
        tokenizer: Any,
    ) -> list[Message]:
        """
        Truncates message list if token count exceeds max_prompt_length.
        """
        if not messages:
            return []

        def count_tokens(msg_list: list[Message]) -> int:
            total = 0
            for m in msg_list:
                if hasattr(tokenizer, "encode_text"):
                    total += len(tokenizer.encode_text(m.content))
                elif hasattr(tokenizer, "encode"):
                    total += len(tokenizer.encode(m.content, add_special_tokens=False))
                else:
                    total += len(m.content.encode("utf-8"))
            return total

        current_token_count = count_tokens(messages)
        if current_token_count <= self.max_prompt_length:
            return messages

        if self.truncation_policy == "reject":
            raise ContextOverflowError(
                f"Conversation token count ({current_token_count}) exceeds max prompt limit ({self.max_prompt_length})"
            )

        # Separate system message if preserve_system_message is True
        system_msg: Message | None = None
        non_system_msgs: list[Message] = []

        for m in messages:
            if m.role == "system" and self.preserve_system_message and system_msg is None:
                system_msg = m
            else:
                non_system_msgs.append(m)

        system_tokens = count_tokens([system_msg]) if system_msg else 0
        available_budget = self.max_prompt_length - system_tokens

        if available_budget <= 0:
            # System message alone consumes full budget
            return [system_msg] if system_msg else []

        if self.truncation_policy == "truncate_oldest":
            # Remove oldest non-system messages until within budget
            kept_msgs: list[Message] = list(non_system_msgs)
            while kept_msgs and count_tokens(kept_msgs) > available_budget:
                kept_msgs.pop(0)

            result = ([system_msg] if system_msg else []) + kept_msgs
            return result

        elif self.truncation_policy == "truncate_middle":
            # Remove messages from the middle of the conversation
            kept_msgs = list(non_system_msgs)
            while len(kept_msgs) > 2 and count_tokens(kept_msgs) > available_budget:
                mid_idx = len(kept_msgs) // 2
                kept_msgs.pop(mid_idx)

            while kept_msgs and count_tokens(kept_msgs) > available_budget:
                kept_msgs.pop(0)

            result = ([system_msg] if system_msg else []) + kept_msgs
            return result

        return messages
