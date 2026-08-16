"""
Unit tests for Optimizers (AdamW, SGDMomentum, RMSProp, LionRef) and Schedulers (CosineWithWarmup).
"""

import unittest
import numpy as np
from nysi.nn.tensor import Tensor
from nysi.optimizers.optimizers import AdamW, LionRef, RMSProp, SGDMomentum
from nysi.optimizers.schedulers import CosineWithWarmup, LinearWarmup


class TestOptimizers(unittest.TestCase):

    def test_optimizer_step_and_serialization(self) -> None:
        p = Tensor(np.array([1.0, 2.0, 3.0]))
        p.grad = np.array([0.1, 0.2, 0.3])

        opt = AdamW([p], lr=1e-3)
        opt.step()

        self.assertEqual(opt.step_count, 1)
        self.assertFalse(np.array_equal(p.data, np.array([1.0, 2.0, 3.0])))

        # Serialization check
        state = opt.state_dict()
        opt2 = AdamW([p], lr=1e-3)
        opt2.load_state_dict(state)
        self.assertEqual(opt2.step_count, 1)

    def test_lion_optimizer_step(self) -> None:
        p = Tensor(np.array([1.0, 2.0, 3.0]))
        p.grad = np.array([0.1, 0.2, 0.3])

        lion = LionRef([p], lr=1e-4)
        lion.step()
        self.assertEqual(lion.step_count, 1)

    def test_cosine_with_warmup_scheduler(self) -> None:
        sched = CosineWithWarmup(base_lr=1e-3, warmup_steps=10, max_steps=100, min_lr=1e-5)
        self.assertEqual(sched.get_lr(0), 1e-4)
        self.assertEqual(sched.get_lr(10), 1e-3)
        self.assertLess(sched.get_lr(50), 1e-3)


if __name__ == "__main__":
    unittest.main()
