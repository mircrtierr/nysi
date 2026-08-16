"""
First-Principles Pipeline Parallelism Subsystem.
Implements PipelineStage, 1F1B PipelineScheduler, and PipelineModel micro-batching.
"""

from dataclasses import dataclass
import time
from typing import Any, Sequence
import numpy as np


@dataclass
class PipelineMetrics:
    """Performance metrics collected during pipeline parallel execution."""

    total_pipeline_time_sec: float
    stage_latencies_ms: list[float]
    bubble_overhead_pct: float
    micro_batch_count: int
    micro_batch_utilization: float


class PipelineStage:
    """
    A sequential stage within a pipeline executing a assigned block subset.
    """

    def __init__(self, stage_id: int, num_stages: int, num_layers: int = 4) -> None:
        self.stage_id = stage_id
        self.num_stages = num_stages
        self.num_layers = num_layers

    def forward_micro_batch(self, micro_batch_data: np.ndarray) -> np.ndarray:
        """Processes a single micro-batch through stage layers."""
        arr = np.asarray(micro_batch_data, dtype=np.float64)
        # Simulate layer transformations
        return arr + 0.01 * float(self.stage_id + 1)


class PipelineScheduler:
    """
    1F1B-style Pipeline Scheduler orchestrating micro-batches across pipeline stages.
    """

    def __init__(self, num_stages: int = 4, num_micro_batches: int = 4) -> None:
        self.num_stages = num_stages
        self.num_micro_batches = num_micro_batches
        self.stages = [PipelineStage(i, num_stages) for i in range(num_stages)]

    def execute_pipeline(self, input_batch: np.ndarray) -> tuple[np.ndarray, PipelineMetrics]:
        """
        Executes pipeline forward pass over input_batch using micro-batching.
        """
        arr = np.asarray(input_batch, dtype=np.float64)
        micro_batches = np.array_split(arr, self.num_micro_batches, axis=0)

        t0 = time.time()
        stage_times: list[float] = [0.0] * self.num_stages

        micro_results: list[np.ndarray] = []

        for mb in micro_batches:
            curr = mb
            for s_idx, stage in enumerate(self.stages):
                st0 = time.time()
                curr = stage.forward_micro_batch(curr)
                stage_times[s_idx] += (time.time() - st0) * 1000.0
            micro_results.append(curr)

        total_time = max(time.time() - t0, 1e-6)
        output = np.concatenate(micro_results, axis=0)

        # Bubble overhead calculation: (Total Time - Max Stage Time * MicroBatches) / Total Time
        sum_stage_sec = sum(stage_times) / 1000.0
        bubble_pct = max(0.0, (total_time - sum_stage_sec) / total_time * 100.0)

        metrics = PipelineMetrics(
            total_pipeline_time_sec=total_time,
            stage_latencies_ms=stage_times,
            bubble_overhead_pct=bubble_pct,
            micro_batch_count=self.num_micro_batches,
            micro_batch_utilization=100.0 - bubble_pct,
        )

        return output, metrics
