"""
Comprehensive Unit & Integration Tests for WarmupCosineScheduler.
"""

import unittest
import numpy as np

from nysi.nn.adamw import AdamW
from nysi.nn.schedulers import WarmupCosineScheduler
from nysi.nn.tensor import Tensor


class TestWarmupCosineScheduler(unittest.TestCase):

    def setUp(self) -> None:
        p = Tensor(np.ones((2, 2)), requires_grad=True)
        self.opt = AdamW([p], lr=0.001)

    def test_initialization_and_validation(self) -> None:
        sched = WarmupCosineScheduler(
            optimizer=self.opt,
            warmup_steps=10,
            total_steps=100,
            max_lr=1e-3,
            min_lr=1e-5,
        )
        self.assertEqual(sched.warmup_steps, 10)
        self.assertEqual(sched.total_steps, 100)

        with self.assertRaises(ValueError):
            WarmupCosineScheduler(self.opt, warmup_steps=-1, total_steps=100, max_lr=1e-3)
        with self.assertRaises(ValueError):
            WarmupCosineScheduler(self.opt, warmup_steps=100, total_steps=10, max_lr=1e-3)

    def test_linear_warmup_phase(self) -> None:
        sched = WarmupCosineScheduler(
            optimizer=self.opt,
            warmup_steps=10,
            total_steps=100,
            max_lr=1e-3,
            initial_lr=0.0,
        )
        lr_0 = sched.get_lr(0)
        self.assertAlmostEqual(lr_0, 0.0)

        lr_5 = sched.get_lr(5)
        self.assertAlmostEqual(lr_5, 5e-4)

        lr_10 = sched.get_lr(10)
        self.assertAlmostEqual(lr_10, 1e-3)

    def test_cosine_decay_phase(self) -> None:
        sched = WarmupCosineScheduler(
            optimizer=self.opt,
            warmup_steps=10,
            total_steps=110,  # 100 decay steps
            max_lr=1e-3,
            min_lr=1e-5,
        )
        # Midpoint of decay (step 60) -> progress 0.5 -> cos(pi/2) = 0 -> midpoint LR
        lr_mid = sched.get_lr(60)
        expected_mid = 1e-5 + 0.5 * (1e-3 - 1e-5)
        self.assertAlmostEqual(lr_mid, expected_mid)

        # End of decay (step 110) -> min_lr
        lr_end = sched.get_lr(110)
        self.assertAlmostEqual(lr_end, 1e-5)

    def test_step_updates_optimizer_lr(self) -> None:
        sched = WarmupCosineScheduler(
            optimizer=self.opt,
            warmup_steps=10,
            total_steps=100,
            max_lr=1e-3,
        )
        for _ in range(5):
            sched.step()
        self.assertAlmostEqual(self.opt.lr, 5e-4)

    def test_state_dict_and_load_state_dict(self) -> None:
        sched = WarmupCosineScheduler(
            optimizer=self.opt,
            warmup_steps=10,
            total_steps=100,
            max_lr=1e-3,
        )
        for _ in range(5):
            sched.step()

        state = sched.state_dict()
        self.assertEqual(state["current_step"], 5)

        sched2 = WarmupCosineScheduler(
            optimizer=self.opt,
            warmup_steps=1,
            total_steps=10,
            max_lr=1.0,
        )
        sched2.load_state_dict(state)
        self.assertEqual(sched2.current_step, 5)
        self.assertAlmostEqual(self.opt.lr, 5e-4)


if __name__ == "__main__":
    unittest.main()
