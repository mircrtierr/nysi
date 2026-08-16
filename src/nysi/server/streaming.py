"""
Server-Sent Events (SSE) Streaming Formatter.
"""

import json
from typing import Any


class SSEFormatter:
    """
    Formats tokens into Server-Sent Events (SSE) text/event-stream chunks.
    """

    @staticmethod
    def format_chunk(content_delta: str, model_name: str = "nysi-v12") -> str:
        """Formats a single token delta into SSE data payload."""
        data = {
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content_delta},
                    "finish_reason": None,
                }
            ],
        }
        return f"data: {json.dumps(data)}\n\n"

    @staticmethod
    def format_done() -> str:
        """Formats the final [DONE] SSE chunk."""
        return "data: [DONE]\n\n"
