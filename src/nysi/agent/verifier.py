"""
Test Verifier and Python Stack Trace Failure Analysis Subsystem.
"""

from dataclasses import dataclass, field
import re
from typing import Any
from nysi.agent.tools import ToolRegistry


@dataclass
class TestResult:
    """Output from test verification run."""

    command: str
    passed: bool
    exit_code: int
    stdout: str
    stderr: str


@dataclass
class TestFailure:
    """Structured failure analysis extracted from test error tracebacks."""

    command: str
    exit_code: int
    stdout: str
    stderr: str
    error_type: str
    failed_test_name: str | None = None
    probable_file: str | None = None
    probable_line: int | None = None
    summary: str = ""
    target_query: str = ""


class Verifier:
    """
    Verifier executing test suites and analyzing failure tracebacks to guide self-correction.
    """

    def run_tests(self, tools: ToolRegistry, command: str = "python -m unittest discover -s tests") -> TestResult:
        """Executes test command via tool registry and returns structured TestResult."""
        res = tools.execute("run_tests", test_command=command)

        meta = res.metadata
        returncode = meta.get("returncode", 1) if isinstance(meta, dict) else 1
        stdout = meta.get("stdout", "") if isinstance(meta, dict) else ""
        stderr = meta.get("stderr", "") if isinstance(meta, dict) else ""

        return TestResult(
            command=command,
            passed=res.success and returncode == 0,
            exit_code=returncode,
            stdout=stdout,
            stderr=stderr,
        )

    def analyze_failure(self, result: TestResult) -> TestFailure:
        """Parses stdout and stderr tracebacks to extract error types, file paths, and target queries."""
        full_text = f"{result.stdout}\n{result.stderr}"

        # Common Python Error Types
        error_types = [
            "SyntaxError",
            "ImportError",
            "ModuleNotFoundError",
            "NameError",
            "TypeError",
            "AttributeError",
            "AssertionError",
            "ValueError",
            "IndexError",
            "KeyError",
        ]

        detected_type = "UnknownError"
        for etype in error_types:
            if etype in full_text:
                detected_type = etype
                break

        # Extract File and Line Number: File "path/to/file.py", line 42
        file_matches = re.findall(r'File "([^"]+)", line (\d+)', full_text)
        probable_file: str | None = None
        probable_line: int | None = None

        if file_matches:
            # Pick last file match (closest to point of exception)
            last_file, last_line = file_matches[-1]
            probable_file = last_file
            probable_line = int(last_line)

        # Extract Failed Test Name: FAIL: test_foo (test_module.TestClass) or ERROR: test_foo
        test_matches = re.findall(r"(?:FAIL|ERROR):\s+([^\s\n]+)", full_text)
        failed_test_name = test_matches[0] if test_matches else None

        # Build summary and target query
        summary_parts = [f"Error: {detected_type}"]
        if failed_test_name:
            summary_parts.append(f"in test '{failed_test_name}'")
        if probable_file:
            summary_parts.append(f"at {probable_file}:{probable_line}")

        summary = " ".join(summary_parts)

        # Construct query for codebase retrieval search during self-correction
        query_terms = [detected_type]
        if failed_test_name:
            query_terms.append(failed_test_name)
        if probable_file:
            query_terms.append(probable_file)

        target_query = " ".join(query_terms)

        return TestFailure(
            command=result.command,
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            error_type=detected_type,
            failed_test_name=failed_test_name,
            probable_file=probable_file,
            probable_line=probable_line,
            summary=summary,
            target_query=target_query,
        )
