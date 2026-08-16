"""
NYSI Phase 10 — Alignment Subsystem (SFT & DPO)
Natively-built Neural/Yielding System Intelligence
"""

from nysi.alignment.data import Conversation, InstructionExample, InstructionCorpus, Message
from nysi.alignment.formatting import ConversationFormatter, ConversationNormalizer, ConversationTemplate
from nysi.alignment.sft_dataset import SFTDataLoader, SFTDataset, SFTExample
from nysi.alignment.masked_loss import MaskedCrossEntropyLoss
from nysi.alignment.sft import SFTConfig, SFTMetrics, SFTTrainingEngine
from nysi.alignment.preference import PreferenceExample
from nysi.alignment.dpo import DPOConfig, DPOExample, DPOTrainingEngine, sequence_log_probability
from nysi.alignment.evaluation import AlignmentEvaluator
from nysi.alignment.quality import InstructionQualityFilter
from nysi.alignment.splits import split_instruction_dataset

__all__ = [
    "Message",
    "Conversation",
    "InstructionExample",
    "InstructionCorpus",
    "ConversationNormalizer",
    "ConversationTemplate",
    "ConversationFormatter",
    "SFTExample",
    "SFTDataset",
    "SFTDataLoader",
    "MaskedCrossEntropyLoss",
    "SFTConfig",
    "SFTMetrics",
    "SFTTrainingEngine",
    "PreferenceExample",
    "DPOConfig",
    "DPOExample",
    "DPOTrainingEngine",
    "sequence_log_probability",
    "AlignmentEvaluator",
    "InstructionQualityFilter",
    "split_instruction_dataset",
]
