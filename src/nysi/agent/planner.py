"""
Agent Planner generating structured step-by-step execution plans.
"""

from typing import Any


class AgentPlanner:
    """
    Planner generating structured execution plans based on user requests and repository metadata.
    """

    def create_plan(self, user_request: str, repo_summary: dict[str, Any] | None = None) -> list[str]:
        """Creates a structured step-by-step execution plan for the user request."""
        req_lower = user_request.lower()

        plan = [
            "1. Inspect repository structure and summary statistics.",
            f"2. Retrieve relevant code chunks for query: '{user_request}'.",
            "3. Read target implementation files and corresponding test files.",
            "4. Design minimal patch to fulfill request.",
            "5. Validate patch against original file contents.",
            "6. Apply patch (or present diff in dry-run/approval mode).",
            "7. Run test verification suite.",
            "8. If tests fail, analyze traceback, self-correct, and re-run tests.",
            "9. Finalize and report results.",
        ]

        if "fix" in req_lower or "test" in req_lower:
            plan.insert(1, "1b. Run initial test suite to observe existing test failures.")

        return plan
