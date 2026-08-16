"""
Unit tests for Distributed Runtime: Workers, IPC, Tensor Parallelism, Pipeline Parallelism, and Checkpointing.
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
from nysi.distributed.checkpoint import (
    DistributedCheckpointMetadata,
    load_distributed_checkpoint,
    save_distributed_checkpoint,
)
from nysi.distributed.collectives import all_gather_concat, all_reduce_sum
from nysi.distributed.coordinator import DistributedCoordinator
from nysi.distributed.messages import DistributedMessage
from nysi.distributed.pipeline import PipelineScheduler
from nysi.distributed.protocol import MessageBus
from nysi.distributed.tensor_parallel import TensorParallelLinear
from nysi.distributed.topology import Topology
from nysi.distributed.worker import DistributedWorker, WorkerStatus


class TestDistributed(unittest.TestCase):

    def test_worker_lifecycle_and_heartbeat(self) -> None:
        worker = DistributedWorker(worker_id="w-0", rank=0, world_size=4)
        self.assertEqual(worker.status, WorkerStatus.STARTING)

        worker.set_status(WorkerStatus.READY)
        hb = worker.report_heartbeat()
        self.assertEqual(hb["status"], WorkerStatus.READY)
        self.assertEqual(hb["rank"], 0)

    def test_ipc_message_bus(self) -> None:
        bus = MessageBus(world_size=2)
        msg = DistributedMessage(source_rank=0, destination_rank=1, message_type="TEST", payload="hello")
        bus.send(msg)

        recv = bus.receive(rank=1, timeout=0.1)
        self.assertIsNotNone(recv)
        self.assertEqual(recv.payload, "hello")

    def test_tensor_parallel_column_numerical_equivalence(self) -> None:
        np.random.seed(42)
        layer = TensorParallelLinear(in_features=16, out_features=32, partition_mode="column", world_size=4, rank=0)
        x = np.random.randn(2, 16)

        err = layer.verify_numerical_equivalence(x)
        self.assertLess(err, 1e-5)

    def test_tensor_parallel_row_numerical_equivalence(self) -> None:
        np.random.seed(42)
        layer = TensorParallelLinear(in_features=16, out_features=32, partition_mode="row", world_size=4, rank=0)
        x = np.random.randn(2, 16)

        err = layer.verify_numerical_equivalence(x)
        self.assertLess(err, 1e-5)

    def test_pipeline_parallel_scheduler(self) -> None:
        sched = PipelineScheduler(num_stages=4, num_micro_batches=4)
        input_data = np.random.randn(8, 16)

        out, metrics = sched.execute_pipeline(input_data)
        self.assertEqual(out.shape, (8, 16))
        self.assertGreater(metrics.micro_batch_utilization, 0.0)

    def test_distributed_checkpoint_and_fault_recovery(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            ckpt_path = os.path.join(temp_dir, "rank_0.ckpt")
            weights = {"w1": np.ones((4, 4), dtype=np.float64)}
            meta = DistributedCheckpointMetadata(world_size=4, rank=0, step=10, epoch=1)

            save_distributed_checkpoint(ckpt_path, weights, meta)

            # Simulate worker termination and recovery
            coord = DistributedCoordinator(world_size=4)
            coord.topology.get_worker(0).set_status(WorkerStatus.FAILED)
            self.assertEqual(coord.topology.get_worker(0).status, WorkerStatus.FAILED)

            coord.recover_worker(0)
            self.assertEqual(coord.topology.get_worker(0).status, WorkerStatus.READY)

            loaded_w, loaded_meta, _ = load_distributed_checkpoint(ckpt_path)
            np.testing.assert_array_equal(loaded_w["w1"], weights["w1"])
            self.assertEqual(loaded_meta.step, 10)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
