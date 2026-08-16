"""
Conversation formatting, text normalization, and Chat ML / template rendering.
"""

from dataclasses import dataclass
import re
from typing import Sequence
from nysi.alignment.data import Conversation, Message
from nysi.alignment.special_tokens import AlignmentSpecialToken


class ConversationNormalizer:
    """Cleans and standardizes raw text within conversation messages."""

    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Normalizes line endings, strips trailing whitespace, removes control characters,
        and collapses excessive blank lines (> 2 newlines).
        """
        if not text:
            return ""

        # Normalize carriage returns
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

        # Strip control characters except newline and tab
        cleaned = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", cleaned)

        # Strip trailing whitespace on each line
        lines = [line.rstrip() for line in cleaned.split("\n")]
        cleaned = "\n".join(lines)

        # Collapse more than two consecutive newlines into two
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        return cleaned.strip()

    @classmethod
    def normalize_conversation(cls, conversation: Conversation) -> Conversation:
        """
        Cleans and normalizes all message content in a conversation.
        Filters out empty messages.
        """
        normalized_messages: list[Message] = []
        for msg in conversation.messages:
            cleaned_content = cls.normalize_text(msg.content)
            if cleaned_content:
                normalized_messages.append(Message(role=msg.role, content=cleaned_content))

        return Conversation(
            messages=normalized_messages,
            conversation_id=conversation.conversation_id,
            metadata=conversation.metadata,
            allow_incomplete=getattr(conversation, "allow_incomplete", False),
        )


@dataclass
class ConversationTemplate:
    """Configurable template for rendering conversational special tokens."""

    bos_token: str = AlignmentSpecialToken.BOS
    eos_token: str = AlignmentSpecialToken.EOS
    system_prefix: str = AlignmentSpecialToken.SYSTEM
    user_prefix: str = AlignmentSpecialToken.USER
    assistant_prefix: str = AlignmentSpecialToken.ASSISTANT


@dataclass
class FormattedSegment:
    """Character offset span tracking for a specific message role in formatted text."""

    role: str
    content: str
    start_char: int
    end_char: int


class ConversationFormatter:
    """Formats Conversation into tokenizable text with character-level role boundaries."""

    @staticmethod
    def format_conversation(
        conversation: Conversation,
        template: ConversationTemplate | None = None,
        include_bos: bool = True,
        include_eos: bool = True,
    ) -> tuple[str, list[FormattedSegment]]:
        """
        Formats conversation into a unified text string and outputs FormattedSegment bounds.
        """
        if template is None:
            template = ConversationTemplate()

        formatted_chunks: list[str] = []
        if include_bos:
            formatted_chunks.append(template.bos_token)

        segments: list[FormattedSegment] = []
        current_char = len(template.bos_token) if include_bos else 0

        for msg in conversation.messages:
            prefix = ""
            if msg.role == "system":
                prefix = f"{template.system_prefix}\n"
            elif msg.role == "user":
                prefix = f"{template.user_prefix}\n"
            elif msg.role == "assistant":
                prefix = f"{template.assistant_prefix}\n"

            formatted_chunks.append(prefix)
            current_char += len(prefix)

            start_c = current_char
            content_text = msg.content
            formatted_chunks.append(content_text)
            current_char += len(content_text)
            end_c = current_char

            suffix = "\n\n"
            formatted_chunks.append(suffix)
            current_char += len(suffix)

            segments.append(
                FormattedSegment(
                    role=msg.role,
                    content=content_text,
                    start_char=start_c,
                    end_char=end_c,
                )
            )

        if include_eos:
            formatted_chunks.append(template.eos_token)

        full_text = "".join(formatted_chunks)

        return full_text, segments
