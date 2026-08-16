"""
SFT Dataset & Data Loader with Response-Only Loss Masking for Multi-Turn Conversations.
"""

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
from nysi.alignment.data import Conversation
from nysi.alignment.formatting import ConversationFormatter, ConversationTemplate, FormattedSegment
from nysi.tokenizer.special_tokens import SpecialToken


@dataclass
class SFTExample:
    """Single tokenized Supervised Fine-Tuning example with input_ids, target_ids, and loss_mask."""

    input_ids: np.ndarray  # Shape: (seq_len,)
    target_ids: np.ndarray  # Shape: (seq_len,)
    loss_mask: np.ndarray  # Shape: (seq_len,), values in {0, 1}
    example_id: str
    total_tokens: int
    supervised_tokens: int
    masked_tokens: int
    utilization_ratio: float


@dataclass
class SFTBatch:
    """Batch of SFT examples ready for training engine."""

    inputs: np.ndarray  # Shape: (batch_size, seq_len)
    targets: np.ndarray  # Shape: (batch_size, seq_len)
    loss_masks: np.ndarray  # Shape: (batch_size, seq_len)


class SFTDataset:
    """
    Supervised Fine-Tuning Dataset tokenizing Conversations and constructing response-only
    loss masks where system/user tokens have mask=0 and assistant tokens have mask=1.
    """

    def __init__(
        self,
        conversations: Sequence[Conversation],
        tokenizer: Any | None = None,
        template: ConversationTemplate | None = None,
        max_seq_len: int = 128,
        pad_token_id: int = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.template = template or ConversationTemplate()
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id

        self.examples: list[SFTExample] = []
        for conv in conversations:
            ex = self._process_conversation(conv)
            if ex is not None:
                self.examples.append(ex)

    def _process_conversation(self, conv: Conversation) -> SFTExample | None:
        """Processes a single conversation into tokenized inputs, targets, and response loss mask."""
        full_text, segments = ConversationFormatter.format_conversation(
            conv, template=self.template, include_bos=True, include_eos=True
        )

        tokens = list(np.frombuffer(full_text.encode("utf-8"), dtype=np.uint8).astype(np.int64))
        if len(tokens) < 2:
            return None

        # Build character/byte spans for assistant segments
        assistant_spans: list[tuple[int, int]] = []
        for seg in segments:
            if seg.role == "assistant":
                assistant_spans.append((seg.start_char, seg.end_char))

        full_tokens_arr = np.array(tokens, dtype=np.int64)

        # Causal LM targets: input_ids = tokens[:-1], target_ids = tokens[1:]
        input_ids = full_tokens_arr[:-1]
        target_ids = full_tokens_arr[1:]

        num_tokens = len(input_ids)
        loss_mask = np.zeros(num_tokens, dtype=np.float64)

        # For character/byte index i+1 corresponding to target_ids[i]
        for i in range(num_tokens):
            char_pos = i + 1
            for a_start, a_end in assistant_spans:
                if a_start <= char_pos < a_end:
                    loss_mask[i] = 1.0
                    break

        # Truncate or pad to max_seq_len
        if num_tokens > self.max_seq_len:
            input_ids = input_ids[: self.max_seq_len]
            target_ids = target_ids[: self.max_seq_len]
            loss_mask = loss_mask[: self.max_seq_len]
        elif num_tokens < self.max_seq_len:
            pad_len = self.max_seq_len - num_tokens
            input_ids = np.pad(input_ids, (0, pad_len), mode="constant", constant_values=self.pad_token_id)
            target_ids = np.pad(target_ids, (0, pad_len), mode="constant", constant_values=self.pad_token_id)
            loss_mask = np.pad(loss_mask, (0, pad_len), mode="constant", constant_values=0.0)

        supervised_cnt = int(np.sum(loss_mask))
        total_cnt = len(input_ids)
        masked_cnt = total_cnt - supervised_cnt
        util_ratio = float(supervised_cnt) / max(total_cnt, 1)

        return SFTExample(
            input_ids=input_ids,
            target_ids=target_ids,
            loss_mask=loss_mask,
            example_id=conv.conversation_id or "ex_0",
            total_tokens=total_cnt,
            supervised_tokens=supervised_cnt,
            masked_tokens=masked_cnt,
            utilization_ratio=util_ratio,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> SFTExample:
        return self.examples[idx]


class SFTDataLoader:
    """DataLoader iterating over SFTDataset producing SFTBatch objects."""

    def __init__(
        self,
        dataset: SFTDataset,
        batch_size: int = 4,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(dataset))

    def __iter__(self) -> "SFTDataLoader":
        if self.shuffle:
            self.rng.shuffle(self.indices)
        self._current_idx = 0
        return self

    def __next__(self) -> SFTBatch:
        if self._current_idx >= len(self.indices):
            raise StopIteration

        batch_indices = self.indices[self._current_idx : self._current_idx + self.batch_size]
        self._current_idx += self.batch_size

        batch_examples = [self.dataset[i] for i in batch_indices]

        inputs = np.vstack([ex.input_ids for ex in batch_examples])
        targets = np.vstack([ex.target_ids for ex in batch_examples])
        loss_masks = np.vstack([ex.loss_mask for ex in batch_examples])

        return SFTBatch(inputs=inputs, targets=targets, loss_masks=loss_masks)
