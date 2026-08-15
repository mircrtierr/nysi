"""
Comprehensive Unit & Integration Tests for Trainer and Overfitting Verification.
"""

import unittest
import numpy as np

from nysi.data.dataset import CausalLMDataset, DataLoader
from nysi.nn.adamw import AdamW
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.schedulers import WarmupCosineScheduler
from nysi.tokenizer import BPETokenizer
from nysi.training.trainer import Trainer


class TestTrainer(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)
        self.corpus = "hello world hello world hello world hello world hello world"
        self.tokenizer = BPETokenizer(vocab_size=100)
        self.tokenizer.train(self.corpus)

    def test_gradient_clipping(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=8,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        opt = AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, max_norm=0.5)

        # Artificially set large gradients
        for p in model.parameters():
            p.grad = np.full_like(p.data, 10.0)

        clip_norm = trainer.clip_gradients(0.5)
        self.assertGreater(clip_norm, 0.5)

        # Check clipped gradient norm
        new_norm_sq = sum(np.sum(p.grad ** 2) for p in model.parameters() if p.grad is not None)
        new_norm = np.sqrt(new_norm_sq)
        self.assertAlmostEqual(new_norm, 0.5, places=5)

    def test_end_to_end_parameter_update(self) -> None:
        """Verifies that model parameters actually update after a training step."""
        model = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=8,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        opt = AdamW(model.parameters(), lr=0.01)
        trainer = Trainer(model, opt, max_norm=1.0)

        dataset = CausalLMDataset(self.corpus, self.tokenizer, sequence_length=4)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        initial_params = [p.data.copy() for p in model.parameters()]

        for inputs, targets in loader:
            trainer.train_step(inputs, targets)
            break

        updated_params = [p.data.copy() for p in model.parameters()]

        # Assert at least some parameter values changed
        changes = [not np.array_equal(p1, p2) for p1, p2 in zip(initial_params, updated_params)]
        self.assertTrue(any(changes))

    def test_tiny_dataset_overfitting_convergence(self) -> None:
        """
        CRITICAL OVERFITTING TEST:
        Trains a small TransformerLanguageModel on a repeating deterministic dataset.
        Asserts clear loss reduction (initial_loss > final_loss) and convergence.
        """
        model = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=16,
            num_heads=2,
            num_layers=1,
            d_ff=32,
            max_len=32,
            seed=42,
        )

        dataset = CausalLMDataset(self.corpus, self.tokenizer, sequence_length=6)
        train_loader = DataLoader(dataset, batch_size=4, shuffle=True, seed=42)

        total_steps = 150
        opt = AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
        sched = WarmupCosineScheduler(opt, warmup_steps=10, total_steps=total_steps, max_lr=0.01, min_lr=0.001)
        trainer = Trainer(model, opt, scheduler=sched, max_norm=1.0)

        initial_metrics = trainer.train_step(*next(iter(train_loader)))
        initial_loss = initial_metrics["loss"]

        step = 1
        history = [initial_loss]
        while step < total_steps:
            for inputs, targets in train_loader:
                m = trainer.train_step(inputs, targets)
                history.append(m["loss"])
                step += 1
                if step >= total_steps:
                    break

        final_loss = history[-1]

        # Assert significant loss reduction
        self.assertLess(final_loss, initial_loss)
        self.assertLess(final_loss, 1.5)

    def test_evaluate_validation_loss(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=8,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        opt = AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt)

        dataset = CausalLMDataset(self.corpus, self.tokenizer, sequence_length=4)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        val_loss = trainer.evaluate(loader)
        self.assertGreater(val_loss, 0.0)
        self.assertFalse(np.isnan(val_loss))


if __name__ == "__main__":
    unittest.main()
