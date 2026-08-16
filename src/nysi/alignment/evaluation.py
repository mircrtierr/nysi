"""
Alignment & Generation Evaluator computing quantitative loss, perplexity, preference accuracy,
margin, and text generation metrics.
"""

from dataclasses import dataclass
import time
from typing import Any, Sequence
import numpy as np
from nysi.alignment.data import Conversation
from nysi.alignment.dpo import DPOExample, sequence_log_probability
from nysi.alignment.formatting import ConversationFormatter, ConversationTemplate
from nysi.alignment.preference import PreferenceExample
from nysi.alignment.sft_dataset import SFTDataLoader, SFTDataset
from nysi.inference.engine import InferenceEngine
from nysi.inference.generation import GenerationConfig
from nysi.nn.activations import Softmax
from nysi.nn.language_model import TransformerLanguageModel


@dataclass
class AlignmentEvalResult:
    """Quantitative Alignment Evaluation Result."""

    sft_loss: float | None = None
    sft_perplexity: float | None = None
    token_accuracy: float | None = None
    preference_accuracy: float | None = None
    mean_preference_margin: float | None = None
    generation_tok_per_sec: float | None = None
    generation_latency_sec: float | None = None
    repetition_rate: float | None = None
    eos_termination_rate: float | None = None


class AlignmentEvaluator:
    """Evaluates alignment quality across instruction loss, preference accuracy, and generation statistics."""

    def __init__(self, tokenizer: Any | None = None) -> None:
        self.tokenizer = tokenizer
        self.softmax = Softmax()

    def evaluate_sft(
        self,
        model: TransformerLanguageModel,
        data_loader: SFTDataLoader,
    ) -> tuple[float, float, float]:
        """
        Evaluates SFT loss, perplexity, and token accuracy.
        """
        total_loss = 0.0
        total_tokens = 0
        correct_tokens = 0

        from nysi.alignment.masked_loss import MaskedCrossEntropyLoss
        masked_loss_fn = MaskedCrossEntropyLoss()

        for batch in data_loader:
            logits = model.forward(batch.inputs, use_cache=False)
            probs = self.softmax.forward(logits)
            loss = masked_loss_fn.forward(probs, batch.targets, batch.loss_masks)
            mask_sum = float(np.sum(batch.loss_masks))

            if mask_sum > 0:
                total_loss += loss * mask_sum
                total_tokens += int(mask_sum)

                preds = np.argmax(logits, axis=-1)
                correct_tokens += int(np.sum((preds == batch.targets) * (batch.loss_masks > 0)))

        avg_loss = total_loss / max(total_tokens, 1)
        ppl = float(np.exp(avg_loss)) if avg_loss < 50.0 else 1e9
        acc = float(correct_tokens) / max(total_tokens, 1)

        return avg_loss, ppl, acc

    def evaluate_preference(
        self,
        policy_model: TransformerLanguageModel,
        reference_model: TransformerLanguageModel,
        examples: list[DPOExample],
        beta: float = 0.1,
    ) -> tuple[float, float]:
        """
        Evaluates preference accuracy and mean log-probability margin.
        """
        correct_count = 0
        total_margin = 0.0

        for ex in examples:
            ref_w, _, _ = sequence_log_probability(
                reference_model, ex.chosen.input_ids[None, :], ex.chosen.target_ids[None, :], ex.chosen.loss_mask[None, :]
            )
            ref_l, _, _ = sequence_log_probability(
                reference_model, ex.rejected.input_ids[None, :], ex.rejected.target_ids[None, :], ex.rejected.loss_mask[None, :]
            )
            pol_w, _, _ = sequence_log_probability(
                policy_model, ex.chosen.input_ids[None, :], ex.chosen.target_ids[None, :], ex.chosen.loss_mask[None, :]
            )
            pol_l, _, _ = sequence_log_probability(
                policy_model, ex.rejected.input_ids[None, :], ex.rejected.target_ids[None, :], ex.rejected.loss_mask[None, :]
            )

            margin = beta * ((pol_w - pol_l) - (ref_w - ref_l))
            total_margin += float(margin)
            if margin > 0:
                correct_count += 1

        total = max(len(examples), 1)
        acc = float(correct_count) / total
        mean_margin = float(total_margin) / total
        return acc, mean_margin

    def evaluate_generation(
        self,
        model: TransformerLanguageModel,
        prompts: list[str],
        max_new_tokens: int = 32,
    ) -> dict[str, float]:
        """
        Evaluates text generation performance, throughput, repetition, and EOS rates.
        """
        if self.tokenizer is None:
            from nysi.tokenizer.bpe import BPETokenizer
            self.tokenizer = BPETokenizer()

        engine = InferenceEngine(model, tokenizer=self.tokenizer)
        gen_cfg = GenerationConfig(max_new_tokens=max_new_tokens, temperature=0.7, use_cache=True)

        total_gen_tokens = 0
        total_latency = 0.0
        eos_count = 0
        repeated_token_count = 0

        for prompt in prompts:
            t0 = time.time()
            res = engine.generate(prompt=prompt, config=gen_cfg)
            elapsed = time.time() - t0
            total_latency += elapsed

            num_new = len(res.generated_tokens)
            total_gen_tokens += max(num_new, 0)

            if res.generated_tokens and res.generated_tokens[-1] == 3:  # EOS token ID 3
                eos_count += 1

            if len(res.generated_tokens) > 1:
                uniq = len(set(res.generated_tokens))
                repeated_token_count += (len(res.generated_tokens) - uniq)

        total_prompts = max(len(prompts), 1)
        return {
            "tokens_per_second": float(total_gen_tokens) / max(total_latency, 1e-6),
            "generation_latency_sec": float(total_latency) / total_prompts,
            "repetition_rate": float(repeated_token_count) / max(total_gen_tokens, 1),
            "eos_termination_rate": float(eos_count) / total_prompts,
        }
