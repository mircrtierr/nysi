"""
15D — Tokenizer Evaluation across Malay, English, Python, C++, JSON, and Markdown samples.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.tokenizer.bpe import BPETokenizer


@dataclass
class TokenizerSampleMetrics:
    sample_name: str
    char_count: int
    byte_count: int
    token_count: int
    bytes_per_token: float
    chars_per_token: float
    compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TokenizerEvaluator:
    """
    Evaluates tokenizer efficiency, compression ratio, and tokenization behavior across languages and domains.
    """

    SAMPLE_CORPUS = {
        "English": "NYSI is a from-scratch neural language model framework implemented in Python and NumPy.",
        "Malay": "NYSI ialah rangka kerja model bahasa neural yang dibina dari awal menggunakan Python.",
        "Malay-English Mixed": "System ini sangat pantas and efficient untuk local AI execution.",
        "Python": "def train_step(model, inputs, targets):\n    logits = model.forward(inputs)\n    return logits",
        "C++": "#include <iostream>\nint main() { std::cout << \"NYSI C++ Kernel\" << std::endl; return 0; }",
        "JSON": "{\"name\": \"NYSI\", \"phase\": 15, \"status\": \"ACTIVE\", \"features\": [\"RoPE\", \"RMSNorm\"]}",
        "Markdown": "# NYSI Phase 15 Final Report\n\n- **Status**: Verified\n- **Tests**: Passing\n",
    }

    @classmethod
    def evaluate(cls, tokenizer: BPETokenizer) -> list[TokenizerSampleMetrics]:
        """Runs tokenizer evaluation over test samples."""
        results: list[TokenizerSampleMetrics] = []

        for name, text in cls.SAMPLE_CORPUS.items():
            chars = len(text)
            raw_bytes = len(text.encode("utf-8"))
            tokens = tokenizer.encode(text)
            tok_count = max(1, len(tokens))

            b_per_t = round(raw_bytes / float(tok_count), 2)
            c_per_t = round(chars / float(tok_count), 2)
            comp_ratio = round(raw_bytes / float(tok_count), 2)

            results.append(
                TokenizerSampleMetrics(
                    sample_name=name,
                    char_count=chars,
                    byte_count=raw_bytes,
                    token_count=tok_count,
                    bytes_per_token=b_per_t,
                    chars_per_token=c_per_t,
                    compression_ratio=comp_ratio,
                )
            )

        return results

    @classmethod
    def to_json(cls, tokenizer: BPETokenizer) -> str:
        res = [m.to_dict() for m in cls.evaluate(tokenizer)]
        return json.dumps(res, indent=2)
