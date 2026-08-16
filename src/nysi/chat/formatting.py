"""
Chat formatting integration utilizing Phase 10 ConversationFormatter and ConversationTemplate.
"""

from typing import Any
from nysi.alignment.data import Conversation, Message
from nysi.alignment.formatting import ConversationFormatter, ConversationNormalizer, ConversationTemplate


class ChatFormatter:
    """
    Formats multi-turn ChatSession conversations for inference.
    Appends assistant prompt header `<ASSISTANT>\\n` to trigger autoregressive response generation.
    """

    def __init__(self, template: ConversationTemplate | None = None) -> None:
        self.template = template if template is not None else ConversationTemplate()

    def format_chat_prompt(self, conversation: Conversation) -> str:
        """
        Formats conversation history into formatted prompt text ending with assistant turn prefix.
        """
        norm_conv = ConversationNormalizer.normalize_conversation(conversation)
        full_text, _ = ConversationFormatter.format_conversation(norm_conv, template=self.template)

        # Append assistant header if not already present at the end
        assistant_header = f"{self.template.assistant_prefix}\n"
        if not full_text.endswith(assistant_header):
            if not full_text.endswith("\n"):
                full_text += "\n"
            full_text += assistant_header

        return full_text
