"""
Memory Summarizer creating concise summary strings for older conversation turns.
"""

from nysi.alignment.data import Message


class MemorySummarizer:
    """
    Summarizes conversation turns for short-term memory context management.
    """

    @staticmethod
    def summarize_messages(messages: list[Message]) -> str:
        """
        Creates a structured summary string of older conversation turns.
        """
        if not messages:
            return ""

        summary_lines = ["Conversation History Summary:"]
        for m in messages:
            if m.role == "system":
                continue
            content_snippet = m.content[:60] + "..." if len(m.content) > 60 else m.content
            summary_lines.append(f"- {m.role.upper()}: {content_snippet}")

        return "\n".join(summary_lines)
