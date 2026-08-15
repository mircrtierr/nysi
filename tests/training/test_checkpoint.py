"""
Comprehensive Unit & Integration Tests for Checkpoint Save and Load.
"""

import os
import shutil
import tempfile
import unittest
import numpy as np

from nysi.data.dataset import CausalLMDataset, DataLoader
from nysi.nn.adamw import AdamW
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.schedulers import WarmupCosineScheduler
from nysi.tokenizer import BPETokenizer
from nysi.training.checkpoint import load_checkpoint, save_checkpoint
from nysi.training.trainer import Trainer


class TestCheckpoint(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)
        self.temp_dir = tempfile.mkdtemp()
        self.ckpt_path = os.path.join(self.temp_dir, "model_checkpoint.pkl")

        self.corpus = "hello world hello world hello world"
        self.tokenizer = BPETokenizer(vocab_size=100)
        self.tokenizer.train(self.corpus)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_checkpoint_save_and_load_equality(self) -> None:
        model1 = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=8,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        opt1 = AdamW(model1.parameters(), lr=1e-3)
        sched1 = WarmupCosineScheduler(opt1, warmup_steps=5, total_steps=20, max_lr=1e-3)
        trainer1 = Trainer(model1, opt1, scheduler=sched1)

        ds = CausalLMDataset(self.corpus, self.tokenizer, sequence_length=4)
        loader = DataLoader(ds, batch_size=2, shuffle=False)

        for inputs, targets in loader:
            trainer1.train_step(inputs, targets)

        # Save checkpoint
        save_checkpoint(
            self.ckpt_path,
            model=model1,
            optimizer=opt1,
            scheduler=sched1,
            step=trainer1.step_count,
            config={"d_model": 8},
        )

        # Create fresh model & optimizer
        model2 = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=8,
            num_heads=2,
            num_layers=1,
            seed=99,  # Different initial weights
        )
        opt2 = AdamW(model2.parameters(), lr=1e-3)
        sched2 = WarmupCosineScheduler(opt2, warmup_steps=5, total_steps=20, max_lr=1e-3)

        meta = load_checkpoint(self.ckpt_path, model=model2, optimizer=opt2, scheduler=sched2)

        self.assertEqual(meta["step"], trainer1.step_count)
        self.assertEqual(meta["config"]["d_model"], 8)

        # Assert all model parameters match exactly
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            np.testing.assert_allclose(p1.data, p2.data)

        # Assert optimizer state matches exactly
        np.testing.assert_allclose(opt1.m[0], opt2.m[0])
        np.testing.assert_allclose(opt1.v[0], opt2.v[0])

    def test_continued_training_after_checkpoint(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=8,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        opt = AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt)

        ds = CausalLMDataset(self.corpus, self.tokenizer, sequence_length=4)
        loader = DataLoader(ds, batch_size=2, shuffle=False)

        for inputs, targets in loader:
            trainer.train_step(inputs, targets)

        save_checkpoint(self.ckpt_path, model=model, optimizer=opt, step=trainer.step_count)

        # Load into new trainer
        model_loaded = TransformerLanguageModel(
            vocab_size=len(self.tokenizer.vocab),
            d_model=8,
            num_heads=2,
            num_layers=1,
            seed=99,
        )
        opt_loaded = AdamW(model_loaded.parameters(), lr=1e-3)
        load_checkpoint(self.ckpt_path, model=model_loaded, optimizer=opt_loaded)
        trainer_loaded = Trainer(model_loaded, opt_loaded)

        # Step both models on same batch
        inputs, targets = next(iter(loader))
        m1 = trainer.train_step(inputs, targets)
        m2 = trainer_loaded.train_step(inputs, targets)

        np.testing.assert_allclose(m1["loss"], m2["loss"])


if __name__ == "__main__":
    unittest.main()
