"""
15B — Reference Architecture Comparison auditing NYSI against educational reference implementations (e.g. LLMs-from-scratch).
"""

from dataclasses import asdict, dataclass
import json
from typing import Any


class ComponentStatus:
    PRESENT = "PRESENT"
    PARTIAL = "PARTIAL"
    MISSING = "MISSING"
    EXPERIMENTAL = "EXPERIMENTAL"


@dataclass
class ComparisonEntry:
    component: str
    nysi_implementation: str
    reference_implementation: str
    status: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReferenceArchitectureComparison:
    """
    Conceptual architectural comparison between NYSI and established educational reference implementations.
    """

    @classmethod
    def get_comparison(cls) -> list[ComparisonEntry]:
        """
        Returns list of audited architectural comparisons.
        """
        entries = [
            ComparisonEntry(
                component="Token Embeddings",
                nysi_implementation="Scratch Embedding lookup table (NumPy)",
                reference_implementation="PyTorch nn.Embedding",
                status=ComponentStatus.PRESENT,
                notes="NYSI implements manual forward and backward lookup passes in pure NumPy.",
            ),
            ComparisonEntry(
                component="Learned Positional Embeddings",
                nysi_implementation="LearnedPositionalEncoding / SinusoidalPositionalEncoding",
                reference_implementation="PyTorch nn.Embedding (GPT-2 style)",
                status=ComponentStatus.PRESENT,
                notes="Position lookup table added to token embeddings.",
            ),
            ComparisonEntry(
                component="Rotary Positional Embeddings (RoPE)",
                nysi_implementation="RotaryPositionalEmbedding (2D pair rotation)",
                reference_implementation="Modern LLMs (Llama, Mistral)",
                status=ComponentStatus.EXPERIMENTAL,
                notes="Phase 15 experimental positional encoding module.",
            ),
            ComparisonEntry(
                component="Causal Multi-Head Attention",
                nysi_implementation="MultiHeadSelfAttention with lower-triangular causal mask",
                reference_implementation="PyTorch CausalSelfAttention",
                status=ComponentStatus.PRESENT,
                notes="Scratch projection matrices Wq, Wk, Wv, Wo with manual backprop.",
            ),
            ComparisonEntry(
                component="Layer Normalization",
                nysi_implementation="LayerNorm (mean & variance normalization across D)",
                reference_implementation="PyTorch nn.LayerNorm",
                status=ComponentStatus.PRESENT,
                notes="Pre-LN transformer block configuration.",
            ),
            ComparisonEntry(
                component="RMSNorm",
                nysi_implementation="RMSNorm (Root Mean Square scaling)",
                reference_implementation="Modern LLMs (Llama)",
                status=ComponentStatus.EXPERIMENTAL,
                notes="Phase 15 experimental normalization layer.",
            ),
            ComparisonEntry(
                component="Position-wise Feed-Forward Network",
                nysi_implementation="FeedForwardNetwork (Linear -> GELU -> Linear)",
                reference_implementation="PyTorch FeedForward",
                status=ComponentStatus.PRESENT,
                notes="Standard GPT GELU feed-forward network.",
            ),
            ComparisonEntry(
                component="SwiGLU Feed-Forward Network",
                nysi_implementation="SwiGLUFeedForwardNetwork (Gate, Up, Down projections)",
                reference_implementation="Modern LLMs (Llama)",
                status=ComponentStatus.EXPERIMENTAL,
                notes="Phase 15 experimental SwiGLU FFN module.",
            ),
            ComparisonEntry(
                component="Autoregressive KV Cache",
                nysi_implementation="KVCache (Incremental key/value sequence cache)",
                reference_implementation="Inference engines (vLLM / llama.cpp)",
                status=ComponentStatus.PRESENT,
                notes="Incremental attention key/value matrix caching.",
            ),
            ComparisonEntry(
                component="Speculative Decoding",
                nysi_implementation="SpeculativeDecoder (Draft model K-candidate sampling)",
                reference_implementation="Speculative sampling literature",
                status=ComponentStatus.PRESENT,
                notes="Phase 13 mathematically correct speculative sampling.",
            ),
            ComparisonEntry(
                component="Distributed Runtime & Tensor Parallelism",
                nysi_implementation="TensorParallelLinear, PipelineStage, MessageBus IPC",
                reference_implementation="Megatron-LM / DeepSpeed",
                status=ComponentStatus.PRESENT,
                notes="Phase 14 first-principles Python stdlib process cluster.",
            ),
        ]
        return entries

    @classmethod
    def to_json(cls) -> str:
        data = [e.to_dict() for e in cls.get_comparison()]
        return json.dumps(data, indent=2)
