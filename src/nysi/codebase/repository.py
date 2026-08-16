"""
Repository scanning, file tree discovery, and metadata extraction.
"""

from dataclasses import dataclass
import os
from typing import Sequence
from nysi.codebase.languages import detect_language

DEFAULT_IGNORE_DIRS: set[str] = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "build",
    "dist",
    "coverage",
    ".pytest_cache",
    ".idea",
    ".vscode",
    ".gemini",
    "scratch",
}

DEFAULT_IGNORE_FILES: set[str] = {
    ".DS_Store",
    "thumbs.db",
    "package-lock.json",
    "yarn.lock",
    "poetry.lock",
}


@dataclass
class RepositoryFile:
    """Metadata for a single file in the repository."""

    relative_path: str
    absolute_path: str
    extension: str
    size_bytes: int
    line_count: int
    is_binary: bool
    language: str


@dataclass
class Repository:
    """Repository model containing discovered files and directories."""

    root_path: str
    files: list[RepositoryFile]
    directories: list[str]

    def summary(self) -> dict[str, int | dict[str, int]]:
        """Returns summary statistics for the scanned repository."""
        lang_counts: dict[str, int] = {}
        total_lines = 0
        total_size = 0

        for f in self.files:
            lang_counts[f.language] = lang_counts.get(f.language, 0) + 1
            total_lines += f.line_count
            total_size += f.size_bytes

        return {
            "total_files": len(self.files),
            "total_directories": len(self.directories),
            "total_lines": total_lines,
            "total_size_bytes": total_size,
            "languages": lang_counts,
        }


class RepositoryScanner:
    """
    Scanner discovering repository files, directories, line counts, sizes, and languages while ignoring specified patterns.
    """

    def __init__(
        self,
        root_path: str,
        ignore_dirs: Sequence[str] | None = None,
        ignore_files: Sequence[str] | None = None,
        max_file_size_bytes: int = 10 * 1024 * 1024,  # 10 MB limit
    ) -> None:
        self.root_path = os.path.abspath(root_path)
        self.ignore_dirs = set(ignore_dirs) if ignore_dirs is not None else DEFAULT_IGNORE_DIRS
        self.ignore_files = set(ignore_files) if ignore_files is not None else DEFAULT_IGNORE_FILES
        self.max_file_size_bytes = max_file_size_bytes

    def is_binary(self, filepath: str) -> bool:
        """Determines if a file is binary by checking for null bytes in the first 8KB."""
        try:
            with open(filepath, "rb") as f:
                chunk = f.read(8192)
                return b"\x00" in chunk
        except Exception:
            return True

    def count_lines(self, filepath: str) -> int:
        """Counts text lines in a file safely."""
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                return sum(1 for _ in f)
        except Exception:
            return 0

    def scan(self) -> Repository:
        """Recursively scans repository root directory."""
        if not os.path.exists(self.root_path):
            raise FileNotFoundError(f"Repository root path does not exist: {self.root_path}")

        files: list[RepositoryFile] = []
        directories: list[str] = []

        for root, dirs, filenames in os.walk(self.root_path):
            # Exclude ignored directories in-place
            dirs[:] = [d for d in dirs if d not in self.ignore_dirs and not d.startswith(".")]

            rel_dir = os.path.relpath(root, self.root_path)
            if rel_dir != ".":
                directories.append(rel_dir.replace("\\", "/"))

            for fname in filenames:
                if fname in self.ignore_files:
                    continue

                abs_path = os.path.join(root, fname)
                rel_path = os.path.relpath(abs_path, self.root_path).replace("\\", "/")

                try:
                    size = os.path.getsize(abs_path)
                except Exception:
                    size = 0

                if size > self.max_file_size_bytes:
                    continue

                binary_flag = self.is_binary(abs_path)
                line_count = 0 if binary_flag else self.count_lines(abs_path)
                ext = os.path.splitext(fname)[1].lower()
                lang = detect_language(rel_path)

                repo_file = RepositoryFile(
                    relative_path=rel_path,
                    absolute_path=abs_path,
                    extension=ext,
                    size_bytes=size,
                    line_count=line_count,
                    is_binary=binary_flag,
                    language=lang,
                )
                files.append(repo_file)

        return Repository(root_path=self.root_path, files=files, directories=directories)
