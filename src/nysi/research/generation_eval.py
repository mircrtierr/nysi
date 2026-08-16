"""
15K — Generation and Capability Evaluator.
"""

from dataclasses import asdict, dataclass
import json
import time
from typing import Any
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator


@dataclass
class GenerationEvalMetrics:
    prompt_tokens: int
    generated_tokens: int
    total_latency_sec: float
    time_to_first_token_sec: float
    tokens_per_second: float
    one_gram_repetition_rate: float
    two_gram_repetition_rate: float
    three_gram_repetition_rate: float
    eos_terminated: bool
    deterministic_reproducible: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GenerationEvaluator:
    """
    Evaluates generation metrics, n-gram repetition rates, latency, and sampling behavior.
    """

    @classmethod
    def evaluate_generation(
        cls,
        generator: TextGenerator,
        prompt: str = "NYSI research benchmark",
        config: GenerationConfig | None = None,
    ) -> GenerationEvalMetrics:
        """Evaluates model generation metrics and n-gram repetition statistics."""
        cfg = config if config is not None else GenerationConfig(max_new_tokens=10, seed=42)

        t0 = time.time()
        res1 = generator.generate(prompt, config=cfg)
        latency = max(time.time() - t0, 1e-6)

        # Verify exact reproducibility under fixed seed
        res2 = generator.generate(prompt, config=cfg)
        reproducible = (res1.all_tokens == res2.all_tokens)

        # Compute n-gram repetition rates
        toks = res1.generated_tokens
        n = len(toks)
        rep1 = 0.0
        rep2 = 0.0
        rep3 = 0.0

        if n > 1:
            rep1 = (n - len(set(toks))) / float(n)
        if n > 2:
            bigrams = [(toks[i], toks[i + 1]) for i in range(n - 1)]
            rep2 = (len(bigrams) - len(set(bigrams))) / float(len(bigrams))
        if n > 3:
            trigrams = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(n - 2)]
            rep3 = (len(trigrams) - len(set(trigrams))) / float(len(trigrams))

        return GenerationEvalMetrics(
            prompt_tokens=res1.prompt_token_count,
            generated_tokens=res1.generated_token_count,
            total_latency_sec=latency,
            time_to_first_token_sec=latency / max(1, res1.generated_token_count),
            tokens_per_second=res1.tokens_per_second,
            one_gram_repetition_rate=round(max(0.0, rep1), 4),
            two_gram_repetition_rate=round(max(0.0, rep2), 4),
            three_gram_repetition_rate=round(max(0.0, rep3), 4),
            eos_terminated=(res1.finish_reason == "eos"),
            deterministic_reproducible=reproducible,
        )
