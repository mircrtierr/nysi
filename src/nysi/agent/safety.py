"""
Repository Sandboxing and Path Safety Validation.
"""

import os


def validate_repository_path(repo_root: str, target_path: str) -> tuple[str, str]:
    """
    Validates and sandboxes requested target_path within repo_root.
    Rejects path traversal (../), absolute escapes outside repo_root, and access to protected paths (.git, .nysi).

    Returns:
        tuple[absolute_target_path, relative_target_path]
    """
    abs_repo = os.path.abspath(repo_root)
    abs_target = os.path.abspath(os.path.join(abs_repo, target_path))

    # 1. Path Traversal & Escape Check
    try:
        common = os.path.commonpath([abs_repo, abs_target])
    except ValueError:
        raise PermissionError(f"Path escape outside repository root rejected: '{target_path}'")

    if common != abs_repo:
        raise PermissionError(f"Path escape outside repository root rejected: '{target_path}'")

    rel_path = os.path.relpath(abs_target, abs_repo).replace("\\", "/")

    # 2. Protected Paths Check
    protected_prefixes = (".git/", ".git", ".nysi/", ".nysi")
    if any(rel_path == p.rstrip("/") or rel_path.startswith(p) for p in protected_prefixes):
        raise PermissionError(f"Access to protected repository path rejected: '{rel_path}'")

    return abs_target, rel_path
