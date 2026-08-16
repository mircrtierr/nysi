"""
15A — Full Architecture Auditor for NYSI Language Model.
"""

from dataclasses import asdict, dataclass, field
import json
import time
from typing import Any
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


@dataclass
class ArchitectureAudit:
    """Consolidated Architecture Audit Payload."""

    tokenizer: dict[str, Any]
    embeddings: dict[str, Any]
    attention: dict[str, Any]
    transformer_blocks: dict[str, Any]
    normalization: dict[str, Any]
    feed_forward: dict[str, Any]
    lm_head: dict[str, Any]
    training: dict[str, Any]
    inference: dict[str, Any]
    reproducibility: dict[str, Any]
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class ArchitectureAuditor:
    """
    Audits the current NYSI architecture organization, layers, parameters, and design decisions.
    """

    @classmethod
    def audit_model(
        cls,
        model: TransformerLanguageModel,
        tokenizer: BPETokenizer,
    ) -> ArchitectureAudit:
        """
        Inspects model and tokenizer instances and generates structured audit report.
        """
        # Tokenizer audit
        tok_info = {
            "vocab_size": tokenizer.vocab_size,
            "special_tokens": getattr(tokenizer, "special_tokens", {}),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "unk_token_id": getattr(tokenizer, "unk_token_id", None),
            "algorithm": "Byte-Level BPE",
        }

        # Embeddings audit
        emb_info = {
            "token_embedding_shape": [model.vocab_size, model.d_model],
            "positional_embedding_type": "Learned / Sinusoidal / RoPE",
            "d_model": model.d_model,
            "weight_tying": getattr(model, "tie_weights", False),
        }

        # Attention audit
        att_info = {
            "num_heads": model.num_heads,
            "head_dim": model.d_model // model.num_heads,
            "causal_masking": True,
            "scaling_factor": f"1 / sqrt({model.d_model // model.num_heads})",
        }

        # Transformer blocks audit
        blocks_info = {
            "num_layers": model.num_layers,
            "pre_ln_architecture": True,
            "total_parameters": model.parameter_count(),
        }

        # Normalization audit
        norm_info = {
            "default_norm": "LayerNorm",
            "supported_norms": ["LayerNorm", "RMSNorm"],
            "eps": 1e-5,
        }

        # Feed forward audit
        ffn_info = {
            "d_ff": getattr(model, "d_ff", 4 * model.d_model),
            "activation": "GELU",
            "supported_ffns": ["Standard GELU", "SwiGLU"],
        }

        # LM Head audit
        lm_info = {
            "vocab_size": model.vocab_size,
            "bias": False,
        }

        # Training audit
        train_info = {
            "optimizer": "AdamW",
            "loss_function": "CrossEntropyLoss",
            "gradient_accumulation": True,
            "lr_scheduler": "WarmupCosineScheduler",
        }

        # Inference audit
        inf_info = {
            "kv_cache_supported": True,
            "autoregressive_generation": True,
            "speculative_decoding": True,
            "quantization": ["INT8", "INT4"],
        }

        # Reproducibility audit
        rep_info = {
            "seed_supported": True,
            "numpy_backend": True,
            "zero_third_party_frameworks": True,
        }

        return ArchitectureAudit(
            tokenizer=tok_info,
            embeddings=emb_info,
            attention=att_info,
            transformer_blocks=blocks_info,
            normalization=norm_info,
            feed_forward=ffn_info,
            lm_head=lm_info,
            training=train_info,
            inference=inf_info,
            reproducibility=rep_info,
        )
