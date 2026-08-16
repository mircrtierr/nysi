"""
18C — MoE Routing Diagnostics, Load Balancing Classifier & Reporting Tool.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np


@dataclass
class MoEDiagnosticReport:
    num_experts: int
    top_k: int
    capacity_factor: float
    routing_status: str  # BALANCED, ACCEPTABLE, IMBALANCED, COLLAPSED
    utilization_mean: float
    utilization_std: float
    utilization_entropy: float
    token_drop_pct: float
    overflow_experts_pct: float
    auxiliary_loss: float
    router_z_loss: float
    active_parameter_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MoEDiagnostics:
    """
    Generates structured routing diagnostic reports and classifies MoE load balance status.
    """

    @classmethod
    def classify_status(
        cls,
        utilization_std: float,
        token_drop_pct: float,
        unused_experts_pct: float,
    ) -> str:
        """Classifies routing quality into BALANCED, ACCEPTABLE, IMBALANCED, or COLLAPSED."""
        if unused_experts_pct >= 50.0 or utilization_std > 0.35:
            return "COLLAPSED"
        elif utilization_std > 0.20 or token_drop_pct > 10.0:
            return "IMBALANCED"
        elif utilization_std > 0.10 or token_drop_pct > 2.0:
            return "ACCEPTABLE"
        else:
            return "BALANCED"

    @classmethod
    def analyze_routing(
        cls,
        expert_utilization: np.ndarray,
        num_experts: int,
        top_k: int,
        capacity_factor: float = 1.25,
        token_drop_pct: float = 0.0,
        overflow_pct: float = 0.0,
        aux_loss: float = 0.0,
        z_loss: float = 0.0,
        active_ratio: float = 0.25,
    ) -> MoEDiagnosticReport:
        """Analyzes expert utilization distribution and produces diagnostic report."""
        u = np.asarray(expert_utilization, dtype=np.float64)
        u_mean = float(np.mean(u))
        u_std = float(np.std(u))

        # Entropy of utilization distribution
        u_safe = np.maximum(u, 1e-12)
        u_norm = u_safe / np.sum(u_safe)
        ent = float(-np.sum(u_norm * np.log(u_norm)))

        unused_pct = float(np.sum(u < 1e-5) / float(num_experts)) * 100.0
        status = cls.classify_status(u_std, token_drop_pct, unused_pct)

        return MoEDiagnosticReport(
            num_experts=num_experts,
            top_k=top_k,
            capacity_factor=capacity_factor,
            routing_status=status,
            utilization_mean=round(u_mean, 4),
            utilization_std=round(u_std, 4),
            utilization_entropy=round(ent, 4),
            token_drop_pct=round(token_drop_pct, 2),
            overflow_experts_pct=round(overflow_pct, 2),
            auxiliary_loss=round(aux_loss, 4),
            router_z_loss=round(z_loss, 4),
            active_parameter_ratio=round(active_ratio, 4),
        )

    @classmethod
    def format_text_report(cls, report: MoEDiagnosticReport) -> str:
        """Formats diagnostic report as text."""
        lines = [
            "============================================================",
            " MOE ROUTING DIAGNOSTIC REPORT",
            "============================================================",
            f"  Experts Count          : {report.num_experts}",
            f"  Top-K Selection        : Top-{report.top_k}",
            f"  Capacity Factor        : {report.capacity_factor}",
            f"  Routing Status         : {report.routing_status}",
            f"  Utilization Mean       : {report.utilization_mean:.4f}",
            f"  Utilization Std        : {report.utilization_std:.4f}",
            f"  Routing Entropy        : {report.utilization_entropy:.4f}",
            f"  Token Drop Rate        : {report.token_drop_pct:.2f}%",
            f"  Auxiliary Load Loss    : {report.auxiliary_loss:.4f}",
            f"  Router Z-Loss          : {report.router_z_loss:.4f}",
            "============================================================",
        ]
        return "\n".join(lines)
