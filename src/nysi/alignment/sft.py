"""
Supervised Fine-Tuning Engine, Configuration, and Training Execution.
"""

from dataclasses import asdict, dataclass
import os
import time
from typing import Any
import numpy as np
from nysi.alignment.masked_loss import MaskedCrossEntropyLoss
from nysi.alignment.sft_dataset import SFTDataLoader, SFTDataset
from nysi.nn.activations import Softmax
from nysi.nn.adamw import AdamW
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.schedulers import WarmupCosineScheduler
from nysi.training.accumulator import GradientAccumulator
from nysi.training.checkpoint import load_training_checkpoint, save_training_checkpoint
from nysi.training.experiment import ExperimentSummary, ExperimentTracker
from nysi.training.metrics import TrainingHistory, TrainingMetrics
from nysi.training.trainer import clip_gradients


@dataclass
class SFTConfig:
    """Configuration options for Supervised Fine-Tuning."""

    vocab_size: int = 300
    d_model: int = 16
    num_heads: int = 4
    num_layers: int = 2
    d_ff: int = 64
    max_seq_len: int = 128
    dropout: float = 0.0
    tie_embeddings: bool = False

    batch_size: int = 4
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    learning_rate: float = 5e-4
    min_learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 10
    total_steps: int = 100
    max_grad_norm: float = 1.0

    checkpoint_dir: str = ".nysi/checkpoints/sft"
    experiments_dir: str = ".nysi/experiments"
    validation_interval: int = 20
    checkpoint_interval: int = 50
    seed: int = 42
    experiment_id: str | None = None

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation_steps

    def save_json(self, filepath: str) -> None:
        """Saves SFTConfig to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        import json
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "SFTConfig":
        """Loads SFTConfig from JSON file."""
        import json
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


@dataclass
class SFTMetrics:
    """Supervised Fine-Tuning Step Metrics."""

    step: int
    epoch: int
    training_loss: float
    validation_loss: float | None
    perplexity: float | None
    supervised_token_count: int
    learning_rate: float
    gradient_norm: float
    tokens_per_second: float
    elapsed_time: float


class SFTTrainingEngine:
    """Engine executing Supervised Fine-Tuning loops with response-only loss masking."""

    def __init__(
        self,
        config: SFTConfig,
        model: TransformerLanguageModel | None = None,
    ) -> None:
        self.config = config

        if model is not None:
            self.model = model
        else:
            self.model = TransformerLanguageModel(
                vocab_size=config.vocab_size,
                d_model=config.d_model,
                num_heads=config.num_heads,
                num_layers=config.num_layers,
                d_ff=config.d_ff,
                max_len=config.max_seq_len,
                tie_embeddings=config.tie_embeddings,
                seed=config.seed,
            )

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        warmup_s = min(config.warmup_steps, config.total_steps)
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=warmup_s,
            total_steps=config.total_steps,
            max_lr=config.learning_rate,
            min_lr=config.min_learning_rate,
        )

        self.accumulator = GradientAccumulator(
            self.model.parameters(),
            accumulation_steps=config.gradient_accumulation_steps,
        )

        self.loss_fn = MaskedCrossEntropyLoss()
        self.softmax = Softmax()
        self.history = TrainingHistory()
        self.tracker = ExperimentTracker(
            experiment_id=config.experiment_id,
            experiments_dir=config.experiments_dir,
        )

        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.total_supervised_tokens = 0

    def resume_from_checkpoint(self, checkpoint_path: str) -> None:
        """Restores model, optimizer, scheduler, RNG state, and step metadata from checkpoint."""
        ckpt = load_training_checkpoint(
            filepath=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            restore_rng=True,
        )
        self.global_step = ckpt.get("step", 0)
        self.epoch = ckpt.get("epoch", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))

    def evaluate(self, val_loader: SFTDataLoader) -> tuple[float, float]:
        """Evaluates masked cross-entropy loss and perplexity on validation set."""
        total_loss = 0.0
        total_tokens = 0

        for batch in val_loader:
            logits = self.model.forward(batch.inputs, use_cache=False)
            probs = self.softmax.forward(logits)
            batch_loss = self.loss_fn.forward(probs, batch.targets, batch.loss_masks)
            mask_sum = float(np.sum(batch.loss_masks))

            if mask_sum > 0:
                total_loss += batch_loss * mask_sum
                total_tokens += int(mask_sum)

        avg_loss = total_loss / max(total_tokens, 1)
        ppl = float(np.exp(avg_loss)) if avg_loss < 50.0 else 1e9
        return avg_loss, ppl

    def train(
        self,
        train_dataset: SFTDataset,
        val_dataset: SFTDataset | None = None,
        resume_checkpoint_path: str | None = None,
        shuffle: bool = True,
    ) -> TrainingHistory:
        """Executes SFT pretraining/fine-tuning loop on train_dataset."""
        if resume_checkpoint_path:
            self.resume_from_checkpoint(resume_checkpoint_path)

        train_loader = SFTDataLoader(
            train_dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=shuffle,
            seed=self.config.seed,
        )

        val_loader = (
            SFTDataLoader(val_dataset, batch_size=self.config.micro_batch_size, shuffle=False, seed=self.config.seed)
            if val_dataset and len(val_dataset) > 0
            else None
        )

        start_time = time.time()
        train_iter = iter(train_loader)

        # Zero parameter gradients
        for p in self.model.parameters():
            p.zero_grad()

        while self.global_step < self.config.total_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                self.epoch += 1
                train_iter = iter(train_loader)
                try:
                    batch = next(train_iter)
                except StopIteration:
                    break

            step_start = time.time()

            # 1. Forward Pass Logits & Softmax Probabilities
            logits = self.model.forward(batch.inputs, use_cache=False)
            probs = self.softmax.forward(logits)

            # 2. Response-Only Masked Loss
            loss = float(self.loss_fn.forward(probs, batch.targets, batch.loss_masks))
            mask_tokens = int(np.sum(batch.loss_masks))
            self.total_supervised_tokens += mask_tokens

            # 3. Backward Pass
            grad_probs = self.loss_fn.backward()
            grad_logits = self.softmax.backward(grad_probs)
            self.model.backward(grad_logits)

            is_update = self.accumulator.accumulate()

            if is_update:
                self.global_step += 1

                # 4. Gradient L2 Norm Clipping
                grad_norm = clip_gradients(self.model.parameters(), self.config.max_grad_norm)

                # 5. Optimizer & Scheduler Step
                self.optimizer.step()
                self.scheduler.step()

                # Reset gradients for next accumulation cycle
                for p in self.model.parameters():
                    p.zero_grad()

                step_time = time.time() - step_start
                tok_per_sec = (mask_tokens * self.config.gradient_accumulation_steps) / max(step_time, 1e-6)
                elapsed = time.time() - start_time

                val_loss: float | None = None
                val_ppl: float | None = None

                # Periodic Validation
                if val_loader and (
                    self.global_step % self.config.validation_interval == 0
                    or self.global_step == self.config.total_steps
                ):
                    val_loss, val_ppl = self.evaluate(val_loader)
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        best_ckpt_file = os.path.join(self.config.checkpoint_dir, "ckpt_best.pkl")
                        save_training_checkpoint(
                            filepath=best_ckpt_file,
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            step=self.global_step,
                            epoch=self.epoch,
                            best_val_loss=self.best_val_loss,
                            history=self.history,
                        )

                metrics = TrainingMetrics(
                    step=self.global_step,
                    epoch=self.epoch,
                    training_loss=loss,
                    validation_loss=val_loss,
                    learning_rate=self.optimizer.lr,
                    gradient_norm=grad_norm,
                    tokens_per_second=tok_per_sec,
                    elapsed_time=elapsed,
                )
                self.history.add(metrics)

                # Periodic Checkpoint Saving
                if (
                    self.global_step % self.config.checkpoint_interval == 0
                    or self.global_step == self.config.total_steps
                ):
                    ckpt_file = os.path.join(
                        self.config.checkpoint_dir, f"ckpt_step_{self.global_step:06d}.pkl"
                    )
                    latest_ckpt_file = os.path.join(self.config.checkpoint_dir, "ckpt_latest.pkl")
                    for target_file in [ckpt_file, latest_ckpt_file]:
                        save_training_checkpoint(
                            filepath=target_file,
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            step=self.global_step,
                            epoch=self.epoch,
                            best_val_loss=self.best_val_loss,
                            history=self.history,
                        )

        # Log Experiment Summary
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        final_loss = self.history.metrics_list[-1].training_loss if self.history.metrics_list else 0.0
        final_ppl = self.history.metrics_list[-1].perplexity if self.history.metrics_list else 0.0
        elapsed_total = time.time() - start_time

        summary = ExperimentSummary(
            experiment_id=self.tracker.experiment_id,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            model_name=f"NYSI_SFT_{self.config.d_model}d_{self.config.num_layers}l",
            parameter_count=self.model.parameter_count(),
            total_training_tokens=self.total_supervised_tokens,
            final_training_loss=final_loss,
            final_validation_loss=self.best_val_loss if self.best_val_loss != float("inf") else None,
            final_perplexity=final_ppl,
            tokens_per_second=self.total_supervised_tokens / max(elapsed_total, 1e-6),
            training_duration_sec=elapsed_total,
            checkpoint_path=os.path.join(self.config.checkpoint_dir, "ckpt_latest.pkl"),
        )
        self.tracker.log_summary(summary)
        return self.history
