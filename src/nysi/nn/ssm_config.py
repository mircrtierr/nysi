"""
19A — State Space Model Configuration with strict dimension validation.
"""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class StateSpaceConfig:
    """
    Configuration for State Space Models (SSM / Mamba / RWKV).
    """

    d_model: int = 16
    d_state: int = 16
    d_in: int = 16
    d_out: int = 16
    dt_min: float = 0.001
    dt_max: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.d_state <= 0:
            raise ValueError(f"d_state must be positive, got {self.d_state}")
        if self.d_in <= 0:
            raise ValueError(f"d_in must be positive, got {self.d_in}")
        if self.d_out <= 0:
            raise ValueError(f"d_out must be positive, got {self.d_out}")
        if self.dt_min <= 0 or self.dt_max <= self.dt_min:
            raise ValueError(f"Invalid dt range [{self.dt_min}, {self.dt_max}]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
