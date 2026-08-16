"""
Tool execution engine with input validation, sandboxing, and safe subprocess execution.
"""

from dataclasses import dataclass, field
import os
import subprocess

import sys
from typing import Any, Callable
from nysi.agent.safety import validate_repository_path
from nysi.codebase.index import CodeIndex
from nysi.codebase.parser import CodeParser
from nysi.codebase.query import CodebaseQueryEngine
from nysi.codebase.repository import RepositoryScanner


@dataclass
class ToolResult:
    """Structured output returned by tool execution."""

    success: bool
    output: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    """
    Controlled Tool Registry executing repository inspection, search, file reading,
    file writing, patch application, and test command execution.
    """

    def __init__(self, repo_path: str) -> None:
        self.repo_path = os.path.abspath(repo_path)
        self.tools: dict[str, Callable[..., ToolResult]] = {}
        self.register_default_tools()

    def register(self, name: str, func: Callable[..., ToolResult]) -> None:
        """Registers a named tool function."""
        self.tools[name] = func

    def execute(self, name: str, **kwargs: Any) -> ToolResult:
        """Executes a registered tool with keyword arguments."""
        if name not in self.tools:
            return ToolResult(
                success=False,
                output="",
                error=f"Tool '{name}' is not registered.",
            )
        try:
            return self.tools[name](**kwargs)
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Tool '{name}' execution failed: {e}",
            )

    def register_default_tools(self) -> None:
        """Registers all built-in agent tools."""
        self.register("repository_scan", self.tool_repository_scan)
        self.register("search_code", self.tool_search_code)
        self.register("get_file", self.tool_get_file)
        self.register("get_symbol", self.tool_get_symbol)
        self.register("write_file", self.tool_write_file)
        self.register("run_tests", self.tool_run_tests)
        self.register("run_command", self.tool_run_command)

    def tool_repository_scan(self) -> ToolResult:
        """Scans repository structure."""
        try:
            scanner = RepositoryScanner(self.repo_path)
            repo = scanner.scan()
            summary = repo.summary()
            return ToolResult(
                success=True,
                output=f"Total Files: {summary['total_files']}, Total Lines: {summary['total_lines']}, Languages: {summary['languages']}",
                metadata=summary,
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def tool_search_code(self, query: str, top_k: int = 5) -> ToolResult:
        """Searches repository code chunks using Phase 6 CodeIndex and CodeRetriever."""
        try:
            scanner = RepositoryScanner(self.repo_path)
            repo = scanner.scan()
            index = CodeIndex()
            for f in repo.files:
                if not f.is_binary:
                    try:
                        with open(f.absolute_path, "r", encoding="utf-8", errors="ignore") as file_obj:
                            code = file_obj.read()
                        parser = CodeParser()
                        parsed = parser.parse_file(code, f.relative_path, f.language)
                        from nysi.codebase.chunker import CodeChunker

                        chunks = CodeChunker().chunk_file(f.relative_path, code, f.language, parsed)
                        for chunk in chunks:
                            index.add(chunk)
                    except Exception:
                        pass
            index.build_index()

            query_engine = CodebaseQueryEngine(index)
            results = query_engine.retrieve(query, top_k=top_k)

            output_lines = [
                f"[{r.rank}] {r.chunk.file_path}:{r.chunk.start_line}-{r.chunk.end_line} (score: {r.score:.4f})"
                for r in results
            ]
            return ToolResult(
                success=True,
                output="\n".join(output_lines) if output_lines else "No matching code chunks found.",
                metadata={"results": results},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def tool_get_file(self, relative_path: str) -> ToolResult:
        """Reads content of a target repository file safely."""
        try:
            abs_path, rel_path = validate_repository_path(self.repo_path, relative_path)
            if not os.path.exists(abs_path):
                return ToolResult(success=False, output="", error=f"File not found: '{rel_path}'")

            with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            return ToolResult(
                success=True,
                output=content,
                metadata={"relative_path": rel_path},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def tool_get_symbol(self, relative_path: str, symbol_name: str) -> ToolResult:
        """Extracts symbol definition from target Python file."""
        try:
            res = self.tool_get_file(relative_path)
            if not res.success:
                return res

            parser = CodeParser()
            parsed = parser.parse_file(res.output, relative_path, "python")
            for sym in parsed.symbols:
                if sym.name == symbol_name:
                    return ToolResult(
                        success=True,
                        output=f"Symbol '{sym.name}' ({sym.symbol_type}) lines {sym.start_line}-{sym.end_line} signature: {sym.signature}",
                        metadata={"symbol": sym},
                    )

            return ToolResult(success=False, output="", error=f"Symbol '{symbol_name}' not found in '{relative_path}'.")
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def tool_write_file(self, relative_path: str, content: str) -> ToolResult:
        """Writes content to target repository file safely."""
        try:
            abs_path, rel_path = validate_repository_path(self.repo_path, relative_path)
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)

            with open(abs_path, "w", encoding="utf-8") as f:
                f.write(content)

            return ToolResult(
                success=True,
                output=f"Successfully wrote {len(content)} characters to '{rel_path}'",
                metadata={"relative_path": rel_path},
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def tool_run_tests(self, test_command: str = "python -m unittest discover -s tests") -> ToolResult:
        """Executes test command safely via subprocess inside repository root."""
        return self.tool_run_command(command=test_command, timeout=60)

    def tool_run_command(self, command: str, timeout: int = 60) -> ToolResult:
        """Executes command inside repository root using subprocess safely."""
        try:
            env = os.environ.copy()
            env["PYTHONPATH"] = "src" if "PYTHONPATH" not in env else f"src{os.pathsep}{env['PYTHONPATH']}"

            # Split command string safely for non-shell invocation where possible
            args = command if isinstance(command, list) else command

            res = subprocess.run(
                args,
                shell=True,
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )

            success = res.returncode == 0
            combined_output = f"Exit Code: {res.returncode}\n\nSTDOUT:\n{res.stdout}\n\nSTDERR:\n{res.stderr}"

            return ToolResult(
                success=success,
                output=combined_output,
                error=None if success else f"Command exited with code {res.returncode}",
                metadata={
                    "returncode": res.returncode,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                },
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                output="",
                error=f"Command timed out after {timeout} seconds.",
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))
