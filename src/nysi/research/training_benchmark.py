"""
15J — Controlled Training Benchmark comparing architectures under strict controlled variables.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
from nysi.research.ablation import AblationConfig, AblationResult, AblationRunner
from nysi.tokenizer.bpe import BPETokenizer


class ControlledTrainingBenchmark:
    """
    Executes comparative benchmarks across Baseline, RoPE, RMSNorm, SwiGLU, and Full Experimental models.
    """

    @classmethod
    def run_benchmark_suite(cls, tokenizer: BPETokenizer) -> list[AblationResult]:
        """
        Executes controlled benchmarks keeping dataset, tokens, seed, steps, and batch size identical.
        """
        matrix = [
            AblationConfig(exp_id="EXP-000_Baseline", position_type="learned", norm_type="layernorm", ffn_type="standard"),
            AblationConfig(exp_id="EXP-001_RoPE", position_type="rope", norm_type="layernorm", ffn_type="standard"),
            AblationConfig(exp_id="EXP-002_RMSNorm", position_type="learned", norm_type="rmsnorm", ffn_type="standard"),
            AblationConfig(exp_id="EXP-003_SwiGLU", position_type="learned", norm_type="layernorm", ffn_type="swiglu"),
            AblationConfig(exp_id="EXP-004_FullExperimental", position_type="rope", norm_type="rmsnorm", ffn_type="swiglu"),
        ]

        results: list[AblationResult] = []
        for cfg in matrix:
            res = AblationRunner.run_experiment(cfg, tokenizer)
            results.append(res)

        return results

    @classmethod
    def to_json(cls, tokenizer: BPETokenizer) -> str:
        res = [r.to_dict() for r in cls.run_benchmark_suite(tokenizer)]
        return json.dumps(res, indent=2)
