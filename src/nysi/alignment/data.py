"""
Instruction & Conversational Data Models and Corpus Loader.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from typing import Any, Iterator, Sequence


VALID_ROLES = {"system", "user", "assistant"}


@dataclass
class Message:
    """A single message within a conversation."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"Invalid message role '{self.role}'. Must be one of {VALID_ROLES}")
        if not isinstance(self.content, str):
            raise ValueError(f"Message content must be string, got {type(self.content)}")

    def is_empty(self) -> bool:
        """Returns True if message content is whitespace or empty."""
        return len(self.content.strip()) == 0

    def to_dict(self) -> dict[str, str]:
        """Serializes Message to dictionary representation."""
        return {"role": self.role, "content": self.content}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        """Deserializes Message from dictionary representation."""
        return cls(role=data["role"], content=data["content"])


@dataclass
class Conversation:
    """A structured multi-turn conversation containing ordered Messages."""

    messages: list[Message]
    conversation_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    allow_incomplete: bool = False

    def __post_init__(self) -> None:
        self.validate()
        if self.conversation_id is None:
            raw_str = "".join(f"{m.role}:{m.content}" for m in self.messages)
            self.conversation_id = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]

    def validate(self) -> None:
        """Validates message roles, non-emptiness, and assistant response presence."""
        if not self.messages:
            raise ValueError("Conversation must contain at least one message")

        has_assistant = False
        for i, msg in enumerate(self.messages):
            if msg.is_empty():
                raise ValueError(f"Empty message content at index {i} (role: {msg.role})")
            if msg.role == "system" and i != 0:
                raise ValueError("System message can only appear at index 0")
            if msg.role == "assistant":
                has_assistant = True

        if not has_assistant and not self.allow_incomplete:
            raise ValueError("Conversation must contain at least one assistant message")

    def to_dict(self) -> dict[str, Any]:
        """Serializes Conversation to dictionary format."""
        return {
            "conversation_id": self.conversation_id,
            "messages": [m.to_dict() for m in self.messages],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Conversation":
        """Deserializes Conversation from dictionary format."""
        msgs = [Message.from_dict(m) for m in data["messages"]]
        return cls(
            messages=msgs,
            conversation_id=data.get("conversation_id"),
            metadata=data.get("metadata", {}),
            allow_incomplete=True,
        )


@dataclass
class InstructionExample:
    """Unified Representation of an Instruction-Input-Output Triplet."""

    instruction: str
    output: str
    input: str = ""
    system: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    example_id: str | None = None

    def __post_init__(self) -> None:
        if not self.instruction.strip():
            raise ValueError("Instruction cannot be empty or whitespace")
        if not self.output.strip():
            raise ValueError("Output cannot be empty or whitespace")
        if self.example_id is None:
            raw_str = f"{self.system}:{self.instruction}:{self.input}:{self.output}"
            self.example_id = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]

    def to_conversation(self) -> Conversation:
        """Converts InstructionExample into a standard multi-turn Conversation."""
        msgs: list[Message] = []
        if self.system.strip():
            msgs.append(Message(role="system", content=self.system.strip()))

        user_content = self.instruction.strip()
        if self.input.strip():
            user_content += f"\n\nInput:\n{self.input.strip()}"

        msgs.append(Message(role="user", content=user_content))
        msgs.append(Message(role="assistant", content=self.output.strip()))

        return Conversation(messages=msgs, metadata=self.metadata)


class InstructionCorpus:
    """Utility class for loading and iterating over instruction datasets (JSON / JSONL)."""

    @staticmethod
    def load_jsonl(filepath: str) -> list[Conversation]:
        """Loads dataset from JSONL file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        convs: list[Conversation] = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                if "messages" in data:
                    convs.append(Conversation.from_dict(data))
                elif "instruction" in data and "output" in data:
                    ex = InstructionExample(
                        instruction=data["instruction"],
                        output=data["output"],
                        input=data.get("input", ""),
                        system=data.get("system", ""),
                    )
                    convs.append(ex.to_conversation())

        return convs

    @staticmethod
    def load_json(filepath: str) -> list[Conversation]:
        """Loads dataset from JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        convs: list[Conversation] = []
        if isinstance(data, list):
            for item in data:
                if "messages" in item:
                    convs.append(Conversation.from_dict(item))
                elif "instruction" in item and "output" in item:
                    ex = InstructionExample(
                        instruction=item["instruction"],
                        output=item["output"],
                        input=item.get("input", ""),
                        system=item.get("system", ""),
                    )
                    convs.append(ex.to_conversation())
        return convs

    @classmethod
    def load_file(cls, filepath: str) -> list[Conversation]:
        """Loads dataset from either JSON or JSONL based on file extension."""
        if filepath.endswith(".jsonl"):
            return cls.load_jsonl(filepath)
        return cls.load_json(filepath)
