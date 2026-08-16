"""
Source code AST parser using Python's built-in ast module with graceful syntax error fallback.
"""

import ast
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class CodeSymbol:
    """Represents a code symbol (class, function, method, import)."""

    name: str
    symbol_type: str  # "class", "function", "method", "import"
    language: str
    file_path: str
    start_line: int
    end_line: int
    parent: str | None = None
    signature: str = ""
    docstring: str = ""


@dataclass
class ParsedFile:
    """Result of parsing a single source file."""

    file_path: str
    language: str
    symbols: list[CodeSymbol] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    has_errors: bool = False
    error_message: str | None = None


class CodeParser:
    """
    Parser using Python's built-in ast module for Python source code analysis,
    with graceful fallback for syntax errors and non-Python files.
    """

    def parse_python_source(self, code_str: str, file_path: str) -> ParsedFile:
        """Parses Python source code using built-in ast module."""
        try:
            tree = ast.parse(code_str, filename=file_path)
        except Exception as e:
            return ParsedFile(
                file_path=file_path,
                language="python",
                symbols=[],
                imports=[],
                has_errors=True,
                error_message=str(e),
            )

        symbols: list[CodeSymbol] = []
        imports: list[str] = []

        class SymbolVisitor(ast.NodeVisitor):
            def __init__(self, file_path: str, code_lines: Sequence[str]) -> None:
                self.file_path = file_path
                self.code_lines = code_lines
                self.current_class: str | None = None

            def visit_Import(self, node: ast.Import) -> None:
                for alias in node.names:
                    imports.append(alias.name)
                    symbols.append(
                        CodeSymbol(
                            name=alias.name,
                            symbol_type="import",
                            language="python",
                            file_path=self.file_path,
                            start_line=node.lineno,
                            end_line=getattr(node, "end_lineno", node.lineno),
                        )
                    )
                self.generic_visit(node)

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                module = node.module or ""
                for alias in node.names:
                    full_name = f"{module}.{alias.name}" if module else alias.name
                    imports.append(full_name)
                    symbols.append(
                        CodeSymbol(
                            name=full_name,
                            symbol_type="import",
                            language="python",
                            file_path=self.file_path,
                            start_line=node.lineno,
                            end_line=getattr(node, "end_lineno", node.lineno),
                        )
                    )
                self.generic_visit(node)

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                prev_class = self.current_class
                self.current_class = node.name

                docstring = ast.get_docstring(node) or ""
                start_line = node.lineno
                end_line = getattr(node, "end_lineno", node.lineno)

                # Reconstruct class signature
                bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
                base_str = f"({', '.join(bases)})" if bases else ""
                signature = f"class {node.name}{base_str}"

                symbols.append(
                    CodeSymbol(
                        name=node.name,
                        symbol_type="class",
                        language="python",
                        file_path=self.file_path,
                        start_line=start_line,
                        end_line=end_line,
                        parent=prev_class,
                        signature=signature,
                        docstring=docstring,
                    )
                )

                self.generic_visit(node)
                self.current_class = prev_class

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._handle_function(node, is_async=False)
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._handle_function(node, is_async=True)
                self.generic_visit(node)

            def _handle_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool) -> None:
                symbol_type = "method" if self.current_class else "function"
                docstring = ast.get_docstring(node) or ""
                start_line = node.lineno
                end_line = getattr(node, "end_lineno", node.lineno)

                # Reconstruct function signature
                prefix = "async def" if is_async else "def"
                if hasattr(ast, "unparse"):
                    try:
                        args_str = ast.unparse(node.args)
                        ret_str = f" -> {ast.unparse(node.returns)}" if node.returns else ""
                        signature = f"{prefix} {node.name}({args_str}){ret_str}"
                    except Exception:
                        signature = f"{prefix} {node.name}(...)"
                else:
                    signature = f"{prefix} {node.name}(...)"

                symbols.append(
                    CodeSymbol(
                        name=node.name,
                        symbol_type=symbol_type,
                        language="python",
                        file_path=self.file_path,
                        start_line=start_line,
                        end_line=end_line,
                        parent=self.current_class,
                        signature=signature,
                        docstring=docstring,
                    )
                )

        code_lines = code_str.splitlines()
        visitor = SymbolVisitor(file_path, code_lines)
        visitor.visit(tree)

        return ParsedFile(
            file_path=file_path,
            language="python",
            symbols=symbols,
            imports=imports,
            has_errors=False,
        )

    def parse_file(self, code_str: str, file_path: str, language: str) -> ParsedFile:
        """Parses a file. Uses AST for Python, and returns basic container for other languages."""
        if language == "python":
            return self.parse_python_source(code_str, file_path)

        # Fallback for non-Python source files
        return ParsedFile(
            file_path=file_path,
            language=language,
            symbols=[],
            imports=[],
            has_errors=False,
        )
