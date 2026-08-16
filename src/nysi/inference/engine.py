"""
Inference Engine orchestrating prompt tokenization, autoregressive sampling, KV-caching, and text decoding.
"""

from typing import Any
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import GenerationResult, TextGenerator
from nysi.nn.layers import Layer


class InferenceEngine:
    """
    High-level Inference Engine for autoregressive text generation.
    Maintains full backward compatibility with Phase 5 interface while utilizing TextGenerator.
    """

    def __init__(self, model: Layer, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.generator = TextGenerator(model=model, tokenizer=tokenizer)

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        """
        Generates text autoregressively from input prompt using specified GenerationConfig.
        """
        res = self.generator.generate(prompt=prompt, config=config, **kwargs)
        # For Phase 5 backwards compatibility, set generated_text to full_text (prompt + generated tokens)
        res.generated_text = res.full_text
        return res

    def generate_greedy(
        self,
        prompt: str,
        max_new_tokens: int = 20,
        use_cache: bool = True,
    ) -> str:
        """Convenience method for deterministic greedy text generation."""
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_cache,
        )
        res = self.generate(prompt, config=config)
        return res.full_text
