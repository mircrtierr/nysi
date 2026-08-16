"""
AutonomousCodingAgent unifying state machine, tool execution, model inference, and self-correction loop.
"""

from typing import Any, Callable
from nysi.agent.loop import AgentLoop
from nysi.agent.state import AgentState
from nysi.agent.tools import ToolRegistry


class AutonomousCodingAgent:
    """
    High-level Autonomous Coding Agent managing repository inspection, retrieval,
    patch generation, verification, and self-correction.
    """

    def __init__(
        self,
        model: Any | None = None,
        tokenizer: Any | None = None,
        repository_path: str = ".",
        max_iterations: int = 5,
        dry_run: bool = False,
        require_approval: bool = False,
        test_command: str = "python -m unittest discover -s tests",
        patch_generator_fn: Callable[[AgentState, ToolRegistry], list[Any]] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.repository_path = repository_path
        self.max_iterations = max_iterations
        self.dry_run = dry_run
        self.require_approval = require_approval
        self.test_command = test_command
        self.patch_generator_fn = patch_generator_fn

    def run(self, user_request: str) -> AgentState:
        """
        Executes the autonomous agent pipeline for the given user_request.
        """
        state = AgentState(
            user_request=user_request,
            repository_path=self.repository_path,
            max_iterations=self.max_iterations,
            dry_run=self.dry_run,
            require_approval=self.require_approval,
        )

        tools = ToolRegistry(self.repository_path)
        loop = AgentLoop(
            tools=tools,
            test_command=self.test_command,
            patch_generator_fn=self.patch_generator_fn,
        )

        final_state = loop.run(state)
        return final_state
