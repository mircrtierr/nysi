"""
21G — Phase 21 Master Research Benchmark.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.research.gradient_checker import GradientChecker
from nysi.research.lm_benchmark import LanguageModelingBenchmark
from nysi.research.overfitting_test import OverfittingTestHarness
from nysi.research.phase21_experiments import Phase21Experiments
from nysi.research.reproducibility import ReproducibilityFramework
from nysi.training.dataset_pipeline import DatasetPipeline
from nysi.training.pretraining_loop import PretrainingLoop


@dataclass
class Phase21BenchmarkReport:
    dataset_pipeline_stats: dict[str, Any]
    pretraining_step_metrics: dict[str, Any]
    gradient_verification_reports: list[dict[str, Any]]
    overfitting_test_report: dict[str, Any]
    lm_benchmark_rows: list[dict[str, Any]]
    experimental_matrix_rows: list[dict[str, Any]]
    reproducibility_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Phase21MasterBenchmark:
    """
    Master Benchmarking Suite for Phase 21 evaluating Dataset Pipeline, Pretraining, Gradient Checks, Overfitting, LM Metrics, and Experiments.
    """

    @classmethod
    def run_all(cls) -> Phase21BenchmarkReport:
        """Executes full Phase 21 master benchmark suite."""
        raw_docs = [
            "NYSI is a language model research framework implemented from first principles.",
            "Selective State Space Models enable linear sequence complexity.",
            "Sparse Mixture of Experts compresses parameter memory efficiently.",
        ]
        _, _, _, ds_stats = DatasetPipeline.process_and_split(raw_docs, seed=42)

        cfg_h = HybridConfig(d_model=16, d_state=16)
        block = HybridBlock(cfg_h, seed=42)

        # Pretraining step metrics
        inp_toks = np.random.randint(0, 16, size=(1, 8))
        tgt_toks = np.roll(inp_toks, -1, axis=1)

        from nysi.optimizers.optimizers import AdamW
        opt = AdamW(block.parameters(), lr=1e-3)
        pretrain_metrics = PretrainingLoop.train_step(block, opt, inp_toks, tgt_toks).to_dict()

        # Gradient check
        grad_reports = [g.to_dict() for g in GradientChecker.check_layer_gradients(
            block, inp_toks, tgt_toks, PretrainingLoop.compute_cross_entropy_loss
        )]

        # Overfitting test
        ffn = FeedForwardNetwork(d_model=16, seed=42)
        overfit_rep = OverfittingTestHarness.run_overfitting_test(ffn, num_steps=30, lr=1e-2).to_dict()

        lm_rows = [l.to_dict() for l in LanguageModelingBenchmark.run_benchmark()]
        exp_rows = [e.to_dict() for e in Phase21Experiments.run_all_experiments()]

        fp = ReproducibilityFramework.generate_fingerprint(seed=42).source_hash

        return Phase21BenchmarkReport(
            dataset_pipeline_stats=ds_stats.to_dict(),
            pretraining_step_metrics=pretrain_metrics,
            gradient_verification_reports=grad_reports,
            overfitting_test_report=overfit_rep,
            lm_benchmark_rows=lm_rows,
            experimental_matrix_rows=exp_rows,
            reproducibility_fingerprint=fp,
        )

    @classmethod
    def to_json(cls) -> str:
        return json.dumps(cls.run_all().to_dict(), indent=2)
