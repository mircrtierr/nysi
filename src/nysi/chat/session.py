"""
ChatSession managing multi-turn conversation history, context window truncation,
response generation, and JSON history export/import.
"""

from dataclasses import asdict
import json
import os
import time
from typing import Any, Iterator
from nysi.alignment.data import Conversation, Message
from nysi.chat.formatting import ChatFormatter
from nysi.inference.context import ContextManager
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator


class ChatSession:
    """
    Stateful Conversational Session for NYSI Language Model.
    """

    def __init__(
        self,
        system_prompt: str = "You are NYSI, a helpful, intelligent AI assistant.",
        context_manager: ContextManager | None = None,
        formatter: ChatFormatter | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.context_manager = (
            context_manager if context_manager is not None else ContextManager()
        )
        self.formatter = formatter if formatter is not None else ChatFormatter()
        self.messages: list[Message] = []
        self._initialize_system_message()

    def _initialize_system_message(self) -> None:
        if self.system_prompt and self.system_prompt.strip():
            self.messages = [Message(role="system", content=self.system_prompt.strip())]
        else:
            self.messages = []

    def set_system_prompt(self, system_prompt: str) -> None:
        """Updates the system prompt and resets conversation history."""
        self.system_prompt = system_prompt.strip()
        self._initialize_system_message()

    def add_user_message(self, content: str) -> Message:
        """Adds a user turn to the conversation history."""
        msg = Message(role="user", content=content.strip())
        self.messages.append(msg)
        return msg

    def add_assistant_message(self, content: str) -> Message:
        """Adds an assistant response turn to the conversation history."""
        msg = Message(role="assistant", content=content.strip())
        self.messages.append(msg)
        return msg

    def clear(self) -> None:
        """Clears all conversation turns, preserving system prompt."""
        self._initialize_system_message()

    def get_conversation(self) -> Conversation:
        """Returns valid Conversation object from current messages."""
        return Conversation(messages=self.messages, allow_incomplete=True)

    def prepare_prompt(self, tokenizer: Any) -> str:
        """
        Truncates conversation using context manager and formats prompt text.
        """
        truncated_msgs = self.context_manager.truncate_messages(self.messages, tokenizer)
        conv = Conversation(messages=truncated_msgs, allow_incomplete=True)
        return self.formatter.format_chat_prompt(conv)

    def generate_response(
        self,
        generator: TextGenerator,
        config: GenerationConfig | None = None,
    ) -> str:
        """
        Generates full assistant response and appends it to session history.
        """
        prompt_text = self.prepare_prompt(generator.tokenizer)
        res = generator.generate(prompt=prompt_text, config=config)

        response_text = res.generated_text.strip()
        for tag in ("<SYSTEM>", "<USER>", "<ASSISTANT>", "<EOS>", "<PAD>"):
            response_text = response_text.replace(tag, "").strip()

        self.add_assistant_message(response_text)
        return response_text

    def stream_response(
        self,
        generator: TextGenerator,
        config: GenerationConfig | None = None,
    ) -> Iterator[str]:
        """
        Streams assistant response tokens iteratively and appends complete text to session history upon completion.
        """
        prompt_text = self.prepare_prompt(generator.tokenizer)
        collected_chunks: list[str] = []

        for delta in generator.stream_generate(prompt=prompt_text, config=config):
            collected_chunks.append(delta)
            yield delta

        full_response = "".join(collected_chunks).strip()
        for tag in ("<SYSTEM>", "<USER>", "<ASSISTANT>", "<EOS>", "<PAD>"):
            full_response = full_response.replace(tag, "").strip()

        self.add_assistant_message(full_response)

    def export_history(self, filepath: str) -> None:
        """Exports session history and metadata to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "system_prompt": self.system_prompt,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "messages": [m.to_dict() for m in self.messages],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_history(self, filepath: str) -> None:
        """Imports session history and metadata from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.system_prompt = data.get("system_prompt", self.system_prompt)
        raw_msgs = data.get("messages", [])
        self.messages = [Message.from_dict(m) for m in raw_msgs]
