"""
Discrete Action Handlers operating on AgentState and ToolRegistry.
"""

from typing import Any
from nysi.agent.patcher import FilePatch, PatchEngine
from nysi.agent.state import AgentState
from nysi.agent.tools import ToolRegistry
from nysi.agent.verifier import Verifier


class BaseAction:
    """Base interface for discrete agent actions."""

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        raise NotImplementedError


class InspectRepositoryAction(BaseAction):
    """Inspects repository file structure and language summary."""

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        state.transition_to("INSPECTING", "Scanning repository structure.")
        res = tools.execute("repository_scan")
        if res.success:
            state.observations.append(f"Repository Summary: {res.output}")
        else:
            state.add_error(f"Repository scan failed: {res.error}")
        return state


class SearchCodeAction(BaseAction):
    """Searches repository code chunks for relevant context."""

    def __init__(self, query: str | None = None, top_k: int = 5) -> None:
        self.query = query
        self.top_k = top_k

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        state.transition_to("RETRIEVING", "Searching codebase for relevant snippets.")
        q = self.query or state.user_request
        res = tools.execute("search_code", query=q, top_k=self.top_k)
        if res.success:
            state.retrieved_context = res.output
            state.observations.append(f"Retrieved Context:\n{res.output}")
        else:
            state.add_error(f"Search code failed: {res.error}")
        return state


class ReadFileAction(BaseAction):
    """Reads content of a target repository file."""

    def __init__(self, relative_path: str) -> None:
        self.relative_path = relative_path

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        res = tools.execute("get_file", relative_path=self.relative_path)
        if res.success:
            state.observations.append(f"Read file '{self.relative_path}' ({len(res.output)} chars).")
        else:
            state.add_error(f"Read file failed: {res.error}")
        return state


class GeneratePatchAction(BaseAction):
    """Generates a proposed FilePatch for a target file."""

    def __init__(
        self,
        file_path: str,
        original_content: str,
        new_content: str,
        reason: str = "",
    ) -> None:
        self.file_path = file_path
        self.original_content = original_content
        self.new_content = new_content
        self.reason = reason

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        state.transition_to("GENERATING", f"Generating patch for '{self.file_path}'.")
        engine = PatchEngine()
        patch = engine.create_patch(
            file_path=self.file_path,
            original_content=self.original_content,
            new_content=self.new_content,
            reason=self.reason,
        )
        state.proposed_patches.append(patch)
        state.observations.append(f"Proposed patch for '{self.file_path}' (Diff lines: {len(patch.diff.splitlines())}).")
        return state


class ApplyPatchAction(BaseAction):
    """Validates and applies proposed patches to disk."""

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        state.transition_to("PATCHING", "Applying proposed patches.")
        engine = PatchEngine()

        for patch in state.proposed_patches:
            if patch in state.applied_patches:
                continue

            success, msg = engine.apply_patch(patch, state.repository_path, dry_run=state.dry_run)
            if success:
                state.applied_patches.append(patch)
                state.observations.append(f"Applied patch: {msg}")
            else:
                state.add_error(f"Failed to apply patch for '{patch.file_path}': {msg}")

        return state


class RunTestsAction(BaseAction):
    """Executes test verification suite."""

    def __init__(self, command: str = "python -m unittest discover -s tests") -> None:
        self.command = command

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        state.transition_to("VERIFYING", f"Running test suite: '{self.command}'.")
        verifier = Verifier()
        test_res = verifier.run_tests(tools, self.command)

        state.test_commands.append(self.command)
        state.test_results.append(
            {
                "command": test_res.command,
                "passed": test_res.passed,
                "exit_code": test_res.exit_code,
                "stdout": test_res.stdout,
                "stderr": test_res.stderr,
            }
        )

        if test_res.passed:
            state.observations.append(f"Test suite PASSED ({test_res.command}).")
        else:
            state.observations.append(f"Test suite FAILED ({test_res.command}, exit code {test_res.exit_code}).")

        return state


class AnalyzeFailureAction(BaseAction):
    """Parses test failure tracebacks and prepares targeted correction queries."""

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        state.transition_to("CORRECTING", "Analyzing test failure tracebacks.")
        if not state.test_results:
            state.add_error("No test results available to analyze.")
            return state

        last_test = state.test_results[-1]
        from nysi.agent.verifier import TestResult

        test_res = TestResult(
            command=last_test["command"],
            passed=last_test["passed"],
            exit_code=last_test["exit_code"],
            stdout=last_test["stdout"],
            stderr=last_test["stderr"],
        )

        verifier = Verifier()
        failure = verifier.analyze_failure(test_res)

        state.observations.append(f"Failure Analysis: {failure.summary}")

        # Execute targeted re-retrieval based on failure traceback
        if failure.target_query:
            search_action = SearchCodeAction(query=failure.target_query, top_k=3)
            state = search_action.execute(state, tools)

        return state


class CompleteAction(BaseAction):
    """Finalizes agent state machine."""

    def __init__(self, message: str = "Agent completed task successfully.") -> None:
        self.message = message

    def execute(self, state: AgentState, tools: ToolRegistry) -> AgentState:
        state.transition_to("COMPLETED", self.message)
        state.final_response = self.message
        return state
