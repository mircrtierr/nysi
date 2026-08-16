"""
Language detection based on file extensions.
"""

import os

LANGUAGE_EXTENSION_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".jsx": "jsx",
    ".tsx": "tsx",
    ".php": "php",
    ".java": "java",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c": "c",
    ".h": "c_header",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".sql": "sql",
}


def detect_language(path: str) -> str:
    """
    Detects language identifier from a file path or extension.
    Returns stable string identifier or 'unknown'.
    """
    path_lower = path.lower()
    if path_lower.endswith(".blade.php"):
        return "laravel_blade"

    ext = os.path.splitext(path_lower)[1]
    return LANGUAGE_EXTENSION_MAP.get(ext, "unknown")
