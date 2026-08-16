"""
Structure-aware and line-based code chunking implementation.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Any
from nysi.codebase.parser import CodeParser, ParsedFile, CodeSymbol


@dataclass
class CodeChunk:
    """Represents a discrete code chunk for indexing and retrieval."""

    chunk_id: str
    file_path: str
    language: str
    symbol_name: str | None
    symbol_type: str | None
    start_line: int
    end_line: int
    parent_symbol: str | None
    source_code: str
    metadata: dict[str, Any] = field(default_factory=dict)


class CodeChunker:
    """
    Structure-aware Code Chunker that prioritizes AST symbol boundaries (classes/functions/methods)
    and falls back to line-based chunking with overlap for non-Python or unparsed files.
    """

    def __init__(
        self,
        max_characters: int = 1500,
        overlap_lines: int = 2,
    ) -> None:
        if max_characters <= 0:
            raise ValueError(f"max_characters must be positive, got {max_characters}")
        if overlap_lines < 0:
            raise ValueError(f"overlap_lines must be non-negative, got {overlap_lines}")

        self.max_characters = max_characters
        self.overlap_lines = overlap_lines
        self.parser = CodeParser()

    def chunk_file(
        self,
        file_path: str,
        source_code: str,
        language: str,
        parsed_file: ParsedFile | None = None,
    ) -> list[CodeChunk]:
        """Chunks a single source file using AST symbols when available, with line-based fallback."""
        if not source_code.strip():
            return []

        if parsed_file is None and language == "python":
            parsed_file = self.parser.parse_file(source_code, file_path, language)

        lines = source_code.splitlines()
        chunks: list[CodeChunk] = []

        # Track covered line ranges to capture remaining uncovered code (e.g. top-level variables, imports)
        covered_lines = set()

        if parsed_file and parsed_file.symbols and not parsed_file.has_errors:
            for sym in parsed_file.symbols:
                if sym.symbol_type == "import":
                    continue

                s_idx = max(0, sym.start_line - 1)
                e_idx = min(len(lines), sym.end_line)

                if s_idx >= e_idx:
                    continue

                chunk_code = "\n".join(lines[s_idx:e_idx])
                if not chunk_code.strip():
                    continue

                for line_no in range(s_idx + 1, e_idx + 1):
                    covered_lines.add(line_no)

                chunk_id = hashlib.sha256(
                    f"{file_path}:{sym.name}:{sym.start_line}:{sym.end_line}".encode("utf-8")
                ).hexdigest()[:16]

                chunk = CodeChunk(
                    chunk_id=chunk_id,
                    file_path=file_path,
                    language=language,
                    symbol_name=sym.name,
                    symbol_type=sym.symbol_type,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    parent_symbol=sym.parent,
                    source_code=chunk_code,
                    metadata={
                        "signature": sym.signature,
                        "docstring": sym.docstring,
                    },
                )
                chunks.append(chunk)

        # Line-based fallback for uncovered code or non-AST files
        uncovered_start: int | None = None
        for idx, line in enumerate(lines, start=1):
            if idx not in covered_lines:
                if uncovered_start is None:
                    uncovered_start = idx
            else:
                if uncovered_start is not None:
                    chunks.extend(
                        self._chunk_line_range(
                            lines, uncovered_start, idx - 1, file_path, language
                        )
                    )
                    uncovered_start = None

        if uncovered_start is not None:
            chunks.extend(
                self._chunk_line_range(lines, uncovered_start, len(lines), file_path, language)
            )

        return chunks

    def _chunk_line_range(
        self,
        lines: Sequence[str],
        start_line: int,
        end_line: int,
        file_path: str,
        language: str,
    ) -> list[CodeChunk]:
        """Chunks a continuous line range using max_characters and overlap_lines sliding window."""
        sub_chunks: list[CodeChunk] = []
        curr_start = start_line

        while curr_start <= end_line:
            curr_lines = []
            curr_chars = 0
            curr_end = curr_start

            while curr_end <= end_line:
                line_str = lines[curr_end - 1]
                if curr_lines and curr_chars + len(line_str) > self.max_characters:
                    break

                curr_lines.append(line_str)
                curr_chars += len(line_str) + 1
                curr_end += 1

            chunk_code = "\n".join(curr_lines)
            actual_end = curr_end - 1

            if chunk_code.strip():
                chunk_id = hashlib.sha256(
                    f"{file_path}:line:{curr_start}:{actual_end}".encode("utf-8")
                ).hexdigest()[:16]

                chunk = CodeChunk(
                    chunk_id=chunk_id,
                    file_path=file_path,
                    language=language,
                    symbol_name=None,
                    symbol_type="code_block",
                    start_line=curr_start,
                    end_line=actual_end,
                    parent_symbol=None,
                    source_code=chunk_code,
                    metadata={},
                )
                sub_chunks.append(chunk)

            if actual_end >= end_line:
                break

            # Move window forward with overlap
            curr_start = max(curr_start + 1, actual_end - self.overlap_lines + 1)

        return sub_chunks
