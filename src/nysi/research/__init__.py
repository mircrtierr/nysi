"""
NYSI Research and Architecture Validation Subsystem package.
"""

from nysi.research.ablation import AblationConfig, AblationResult, AblationRunner
from nysi.research.audit import ArchitectureAudit, ArchitectureAuditor
from nysi.research.correctness import CorrectnessReport, TransformerCorrectnessVerifier
from nysi.research.generation_eval import GenerationEvalMetrics, GenerationEvaluator
from nysi.research.initialization_eval import InitDiagnostics, InitializationEvaluator
from nysi.research.reference_comparison import (
    ComparisonEntry,
    ComponentStatus,
    ReferenceArchitectureComparison,
)
from nysi.research.reproducibility import ExperimentFingerprint, ReproducibilityFramework
from nysi.research.tokenizer_eval import TokenizerEvaluator, TokenizerSampleMetrics
from nysi.research.training_benchmark import ControlledTrainingBenchmark

__all__ = [
    "ArchitectureAudit",
    "ArchitectureAuditor",
    "ComponentStatus",
    "ComparisonEntry",
    "ReferenceArchitectureComparison",
    "CorrectnessReport",
    "TransformerCorrectnessVerifier",
    "TokenizerSampleMetrics",
    "TokenizerEvaluator",
    "InitDiagnostics",
    "InitializationEvaluator",
    "AblationConfig",
    "AblationResult",
    "AblationRunner",
    "ControlledTrainingBenchmark",
    "GenerationEvalMetrics",
    "GenerationEvaluator",
    "ExperimentFingerprint",
    "ReproducibilityFramework",
]
