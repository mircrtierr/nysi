"""
15L — Reproducibility Framework generating SHA-256 Experiment Fingerprints.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import platform
import sys
import time
from typing import Any
import numpy as np


@dataclass
class ExperimentFingerprint:
    seed: int
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    numpy_version: str = field(default_factory=lambda: np.__version__)
    platform_info: str = field(default_factory=platform.platform)
    model_config_hash: str = ""
    dataset_hash: str = ""
    source_hash: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class ReproducibilityFramework:
    """
    Generates deterministic SHA-256 experiment fingerprints and validates reproducibility.
    """

    @classmethod
    def generate_fingerprint(
        cls,
        seed: int = 42,
        model_config: dict[str, Any] | None = None,
        dataset_str: str = "NYSI_RESEARCH_CORPUS",
    ) -> ExperimentFingerprint:
        """Generates structured experiment fingerprint."""
        cfg_str = json.dumps(model_config or {}, sort_keys=True)
        m_hash = hashlib.sha256(cfg_str.encode("utf-8")).hexdigest()[:16]
        d_hash = hashlib.sha256(dataset_str.encode("utf-8")).hexdigest()[:16]

        raw_src = f"{seed}:{m_hash}:{d_hash}"
        s_hash = hashlib.sha256(raw_src.encode("utf-8")).hexdigest()[:16]

        return ExperimentFingerprint(
            seed=seed,
            model_config_hash=m_hash,
            dataset_hash=d_hash,
            source_hash=s_hash,
        )

    @classmethod
    def verify_reproducibility(
        cls,
        fp1: ExperimentFingerprint,
        fp2: ExperimentFingerprint,
    ) -> bool:
        """Verifies if two experiment fingerprints match."""
        return (
            fp1.seed == fp2.seed
            and fp1.model_config_hash == fp2.model_config_hash
            and fp1.dataset_hash == fp2.dataset_hash
            and fp1.source_hash == fp2.source_hash
        )
