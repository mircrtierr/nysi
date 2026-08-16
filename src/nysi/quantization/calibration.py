"""
Quantization Calibration Utilities for collecting weight and activation statistics.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class LayerCalibrationStats:
    """Activation statistics collected for a layer during calibration."""

    layer_name: str
    min_val: float
    max_val: float
    mean_val: float
    std_val: float
    abs_max: float


class CalibrationManager:
    """
    Collects dynamic activation statistics across sample prompt inputs.
    """

    def __init__(self) -> None:
        self.stats: dict[str, LayerCalibrationStats] = {}

    def observe(self, layer_name: str, tensor: np.ndarray) -> None:
        """Records min, max, mean, std, and abs_max for a layer output tensor."""
        arr = np.asarray(tensor, dtype=np.float64)
        min_v = float(np.min(arr)) if arr.size > 0 else 0.0
        max_v = float(np.max(arr)) if arr.size > 0 else 0.0
        mean_v = float(np.mean(arr)) if arr.size > 0 else 0.0
        std_v = float(np.std(arr)) if arr.size > 0 else 0.0
        abs_m = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0

        self.stats[layer_name] = LayerCalibrationStats(
            layer_name=layer_name,
            min_val=min_v,
            max_val=max_v,
            mean_val=mean_v,
            std_val=std_v,
            abs_max=abs_m,
        )
