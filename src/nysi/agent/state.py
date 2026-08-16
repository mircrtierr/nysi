"""
Explicit AgentState and State Machine Transitions.
"""

from dataclasses import dataclass, field
from typing import Any

VALID_AGENT_STATES: set[str] = {
    "IDLE",
    "PLANNING",
    "INSPECTING",
    "RETRIEVING",
    "GENERATING",
    "PATCHING",
    "VERIFYING",
    "CORRECTING",
    "COMPLETED",
    "FAILED",
}


@dataclass
class AgentState:
    """
    Explicit Agent State Machine tracking execution status, plan, observations,
    retrieved code context, patches, test results, iteration count, and errors.
    """

    user_request: str
    repository_path: str
    status: str = "IDLE"
    current_plan: list[str] = field(default_factory=list)
    current_step: int = 0
    observations: list[str] = field(default_factory=list)
    retrieved_context: str = ""
    proposed_patches: list[Any] = field(default_factory=list)
    applied_patches: list[Any] = field(default_factory=list)
    test_commands: list[str] = field(default_factory=list)
    test_results: list[dict[str, Any]] = field(default_factory=list)
    iteration_count: int = 0
    max_iterations: int = 5
    errors: list[str] = field(default_factory=list)
    dry_run: bool = False
    require_approval: bool = False
    final_response: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_AGENT_STATES:
            raise ValueError(f"Invalid initial state '{self.status}'. Must be one of {VALID_AGENT_STATES}")

    def transition_to(self, new_status: str, observation: str | None = None) -> None:
        """Transitions agent state machine to new_status safely."""
        if new_status not in VALID_AGENT_STATES:
            raise ValueError(f"Invalid state transition to '{new_status}'. Must be one of {VALID_AGENT_STATES}")

        self.status = new_status
        if observation:
            self.observations.append(f"[{new_status}] {observation}")

    def add_error(self, error_msg: str) -> None:
        """Records an error message in state."""
        self.errors.append(error_msg)
        self.observations.append(f"[ERROR] {error_msg}")
