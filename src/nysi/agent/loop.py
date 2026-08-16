"""
Agent Loop orchestrating state machine, tool execution, patch application, and self-correction.
"""

from typing import Any, Callable
from nysi.agent.actions import (
    AnalyzeFailureAction,
    ApplyPatchAction,
    CompleteAction,
    InspectRepositoryAction,
    RunTestsAction,
    SearchCodeAction,
)
from nysi.agent.planner import AgentPlanner
from nysi.agent.state import AgentState
from nysi.agent.tools import ToolRegistry


class AgentLoop:
    """
    Autonomous Agent Loop orchestrating state machine, tool calls, patch verification,
    and self-correction iterations.
    """

    def __init__(
        self,
        tools: ToolRegistry,
        test_command: str = "python -m unittest discover -s tests",
        patch_generator_fn: Callable[[AgentState, ToolRegistry], list[Any]] | None = None,
    ) -> None:
        self.tools = tools
        self.test_command = test_command
        self.patch_generator_fn = patch_generator_fn
        self.planner = AgentPlanner()

    def step(self, state: AgentState) -> AgentState:
        """Executes a single step or iteration of the agent loop."""
        return self.run(state)

    def run(self, state: AgentState) -> AgentState:
        """Runs the complete autonomous agent loop until completion or max iterations."""
        # 1. State: PLANNING
        state.transition_to("PLANNING", f"Planning task for request: '{state.user_request}'")
        state.current_plan = self.planner.create_plan(state.user_request)

        # 2. State: INSPECTING & RETRIEVING
        InspectRepositoryAction().execute(state, self.tools)
        SearchCodeAction().execute(state, self.tools)

        # 3. Autonomous Patch-Test-Correct Loop
        while state.iteration_count < state.max_iterations:
            state.iteration_count += 1
            state.observations.append(f"--- Iteration {state.iteration_count}/{state.max_iterations} ---")

            # Generate patches via patch_generator_fn if provided
            if self.patch_generator_fn is not None:
                patches = self.patch_generator_fn(state, self.tools)
                for p in patches:
                    if p not in state.proposed_patches:
                        state.proposed_patches.append(p)

            # Apply proposed patches
            ApplyPatchAction().execute(state, self.tools)

            # Run test verification suite
            RunTestsAction(command=self.test_command).execute(state, self.tools)

            if state.test_results and state.test_results[-1]["passed"]:
                CompleteAction("Task completed successfully. All tests passed.").execute(state, self.tools)
                return state

            if state.iteration_count >= state.max_iterations:
                state.transition_to("FAILED", f"Max iterations ({state.max_iterations}) reached without passing tests.")
                return state

            # Analyze failure traceback to prepare next iteration retrieval query
            AnalyzeFailureAction().execute(state, self.tools)

        return state
