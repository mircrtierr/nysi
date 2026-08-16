"""
NYSI Autonomous Coding Agent Subsystem.
"""

from nysi.agent.actions import (
    AnalyzeFailureAction,
    ApplyPatchAction,
    BaseAction,
    CompleteAction,
    GeneratePatchAction,
    InspectRepositoryAction,
    ReadFileAction,
    RunTestsAction,
    SearchCodeAction,
)
from nysi.agent.agent import AutonomousCodingAgent
from nysi.agent.loop import AgentLoop
from nysi.agent.patcher import FilePatch, PatchEngine, PatchSet
from nysi.agent.planner import AgentPlanner
from nysi.agent.safety import validate_repository_path
from nysi.agent.state import AgentState
from nysi.agent.tools import ToolRegistry, ToolResult
from nysi.agent.verifier import TestFailure, TestResult, Verifier

__all__ = [
    "AutonomousCodingAgent",
    "AgentState",
    "AgentLoop",
    "AgentPlanner",
    "ToolRegistry",
    "ToolResult",
    "FilePatch",
    "PatchSet",
    "PatchEngine",
    "Verifier",
    "TestResult",
    "TestFailure",
    "validate_repository_path",
    "BaseAction",
    "InspectRepositoryAction",
    "SearchCodeAction",
    "ReadFileAction",
    "GeneratePatchAction",
    "ApplyPatchAction",
    "RunTestsAction",
    "AnalyzeFailureAction",
    "CompleteAction",
]
