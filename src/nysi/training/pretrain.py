"""
Pretraining Engine V2 orchestrating gradient accumulation, model pretraining, validation,
experiment tracking, and Checkpoint V2 management.
"""

import os
import time
from typing import Any
import numpy as np
from nysi.data.sharding import ShardedDataLoader, ShardedTokenDataset
from nysi.nn.activations import Softmax
from nysi.nn.adamw import AdamW
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.losses import CrossEntropyLoss
from nysi.nn.schedulers import WarmupCosineScheduler
from nysi.training.accumulator import GradientAccumulator
from nysi.training.checkpoint import load_training_checkpoint, save_training_checkpoint
from nysi.training.config import PretrainingConfig
from nysi.training.experiment import ExperimentSummary, ExperimentTracker
from nysi.training.metrics import TrainingHistory, TrainingMetrics
from nysi.training.trainer import clip_gradients
from nysi.training.validation import evaluate_dataset


class PretrainingEngine:
    """
    Pretraining Engine V2 orchestrating gradient accumulation, experiment tracking,
    validation evaluation, and Checkpoint V2 management.
    """

    def __init__(self, config: PretrainingConfig, tokenizer: Any | None = None) -> None:
        self.config = config
        self.tokenizer = tokenizer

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

        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=config.total_steps,
            max_lr=config.learning_rate,
            min_lr=config.min_learning_rate,
        )

        self.accumulator = GradientAccumulator(
            self.model.parameters(),
            accumulation_steps=config.gradient_accumulation_steps,
        )

        self.loss_fn = CrossEntropyLoss()
        self.softmax = Softmax()
        self.history = TrainingHistory()
        self.tracker = ExperimentTracker(
            experiment_id=config.experiment_id,
            experiments_dir=os.path.join(config.checkpoint_dir, "experiments"),
        )

        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")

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
        if ckpt.get("history") is not None:
            self.history = ckpt["history"]

    def train(
        self,
        dataset: ShardedTokenDataset,
        resume_checkpoint_path: str | None = None,
    ) -> TrainingHistory:
        """
        Executes pretraining loop on dataset across configured total_steps with gradient accumulation.
        """
        if resume_checkpoint_path:
            self.resume_from_checkpoint(resume_checkpoint_path)

        train_loader = ShardedDataLoader(
            dataset,
            batch_size=self.config.batch_size,
            split="train",
            shuffle=True,
            seed=self.config.seed,
        )

        has_val = dataset.get_num_samples("val") > 0
        val_loader = (
            ShardedDataLoader(
                dataset,
                batch_size=self.config.batch_size,
                split="val",
                shuffle=False,
                seed=self.config.seed,
            )
            if has_val
            else None
        )

        start_time = time.time()
        train_iter = iter(train_loader)

        self.tracker.log_config(self.config)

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

            # 2. Loss Computation
            loss = float(self.loss_fn.forward(probs, batch.targets))

            # 3. Backward Pass & Gradient Accumulation Scaling (1 / K)
            grad_probs = self.loss_fn.backward()
            grad_logits = self.softmax.backward(grad_probs)
            self.model.backward(grad_logits)

            is_update = self.accumulator.accumulate()

            if is_update:
                self.global_step += 1

                # 4. Gradient L2 Norm Clipping
                grad_norm = clip_gradients(self.model.parameters(), self.config.gradient_clip_norm)

                # 5. Optimizer & Scheduler Step
                self.optimizer.step()
                self.scheduler.step()

                # Reset gradients for next accumulation cycle
                for p in self.model.parameters():
                    p.zero_grad()

                step_time = time.time() - step_start
                tokens_in_effective_batch = batch.inputs.size * self.config.gradient_accumulation_steps
                tok_per_sec = tokens_in_effective_batch / max(step_time, 1e-6)
                elapsed = time.time() - start_time

                val_loss: float | None = None
                val_ppl: float | None = None

                # Periodic Validation
                if val_loader and (
                    self.global_step % self.config.validation_interval == 0
                    or self.global_step == self.config.total_steps
                ):
                    val_res = evaluate_dataset(self.model, val_loader, self.loss_fn)
                    val_loss = val_res["loss"]
                    val_ppl = val_res["perplexity"]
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
                            config=self.config,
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

                # Periodic Checkpoint Saving & Latest Checkpoint Update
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
                            config=self.config,
                        )

        # Export metrics and experiment summary
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        self.history.save_json(os.path.join(self.config.checkpoint_dir, "history.json"))
        self.history.save_csv(os.path.join(self.config.checkpoint_dir, "history.csv"))
        self.tracker.log_history(self.history)

        final_loss = self.history.metrics_list[-1].training_loss if self.history.metrics_list else 0.0
        final_ppl = self.history.metrics_list[-1].perplexity if self.history.metrics_list else 0.0
        elapsed_total = time.time() - start_time

        summary = ExperimentSummary(
            experiment_id=self.tracker.experiment_id,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            model_name=f"NYSI_{self.config.d_model}d_{self.config.num_layers}l",
            parameter_count=self.model.parameter_count(),
            total_training_tokens=self.global_step * self.config.effective_batch_size * self.config.max_seq_len,
            final_training_loss=final_loss,
            final_validation_loss=self.best_val_loss if self.best_val_loss != float("inf") else None,
            final_perplexity=final_ppl,
            tokens_per_second=(self.global_step * self.config.effective_batch_size * self.config.max_seq_len) / max(elapsed_total, 1e-6),
            training_duration_sec=elapsed_total,
            checkpoint_path=os.path.join(self.config.checkpoint_dir, "ckpt_latest.pkl"),
        )
        self.tracker.log_summary(summary)

        return self.history
