"""
Pre-trained Model Evaluation Subsystem for validation loss, perplexity, and text generation benchmarks.
"""

from typing import Any
from nysi.inference.engine import InferenceEngine
from nysi.inference.generation import GenerationConfig
from nysi.training.validation import evaluate_dataset


class Evaluator:
    """
    Evaluator performing validation loss, perplexity, and generation benchmarks on pre-trained models.
    """

    def __init__(self, model: Any, tokenizer: Any | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.inference_engine = InferenceEngine(model, tokenizer) if tokenizer else None

    def evaluate_loss_and_perplexity(self, val_loader: Any) -> dict[str, float]:
        """Evaluates cross-entropy loss and perplexity on validation loader."""
        return evaluate_dataset(self.model, val_loader)

    def evaluate_generation(
        self,
        prompt: str,
        gen_config: GenerationConfig | None = None,
    ) -> dict[str, Any]:
        """Evaluates autoregressive generation on prompt."""
        if self.inference_engine is None:
            raise ValueError("Evaluator requires a tokenizer to run text generation benchmarks.")

        if gen_config is None:
            gen_config = GenerationConfig(max_new_tokens=20, do_sample=False)

        res = self.inference_engine.generate(prompt, config=gen_config)
        return {
            "prompt": prompt,
            "generated_text": res.generated_text,
            "prompt_tokens": res.prompt_tokens,
            "generated_tokens": res.generated_tokens,
            "total_tokens": len(res.all_tokens),
        }

    def evaluate_all(
        self,
        val_loader: Any | None = None,
        prompts: list[str] | None = None,
    ) -> dict[str, Any]:
        """Runs comprehensive evaluation suite."""
        results: dict[str, Any] = {}

        if val_loader is not None:
            results["validation"] = self.evaluate_loss_and_perplexity(val_loader)

        if prompts and self.inference_engine is not None:
            gen_results = []
            for p in prompts:
                gen_results.append(self.evaluate_generation(p))
            results["generation"] = gen_results

        return results
