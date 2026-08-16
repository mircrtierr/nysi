"""
Safe File Patching Engine with unified diff generation and stale content validation.
"""

from dataclasses import dataclass, field
import difflib
import os
from nysi.agent.safety import validate_repository_path


@dataclass
class FilePatch:
    """Represents a single file patch with unified diff and validation info."""

    file_path: str
    original_content: str
    new_content: str
    diff: str
    reason: str = ""


@dataclass
class PatchSet:
    """Collection of file patches."""

    patches: list[FilePatch] = field(default_factory=list)


class PatchEngine:
    """
    Patching Engine creating unified diffs, validating target content on disk,
    and applying patches safely with dry-run support.
    """

    def create_patch(
        self,
        file_path: str,
        original_content: str,
        new_content: str,
        reason: str = "",
    ) -> FilePatch:
        """Generates a unified diff between original and new file content."""
        orig_lines = original_content.splitlines(keepends=True)
        new_lines = new_content.splitlines(keepends=True)

        # Add newline at end if missing for proper diffing
        if orig_lines and not orig_lines[-1].endswith("\n"):
            orig_lines[-1] += "\n"
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"

        diff_gen = difflib.unified_diff(
            orig_lines,
            new_lines,
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
        )
        diff_str = "".join(diff_gen)

        return FilePatch(
            file_path=file_path,
            original_content=original_content,
            new_content=new_content,
            diff=diff_str,
            reason=reason,
        )

    def validate_patch(self, patch: FilePatch, repo_root: str) -> tuple[bool, str]:
        """Validates that target file on disk matches expected original content."""
        try:
            abs_path, rel_path = validate_repository_path(repo_root, patch.file_path)

            if os.path.exists(abs_path):
                with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
                    disk_content = f.read()

                # Normalize line endings for comparison
                norm_disk = disk_content.replace("\r\n", "\n")
                norm_orig = patch.original_content.replace("\r\n", "\n")

                if norm_disk != norm_orig:
                    return False, f"Target file '{rel_path}' content on disk has changed or does not match expected original content."

            return True, "Patch is valid."
        except Exception as e:
            return False, f"Patch validation failed: {e}"

    def apply_patch(self, patch: FilePatch, repo_root: str, dry_run: bool = False) -> tuple[bool, str]:
        """Validates and applies patch to target file on disk."""
        valid, msg = self.validate_patch(patch, repo_root)
        if not valid:
            return False, msg

        if dry_run:
            return True, f"Dry-run: patch for '{patch.file_path}' validated but not written to disk."

        try:
            abs_path, rel_path = validate_repository_path(repo_root, patch.file_path)
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)

            with open(abs_path, "w", encoding="utf-8") as f:
                f.write(patch.new_content)

            return True, f"Successfully applied patch to '{rel_path}'."
        except Exception as e:
            return False, f"Failed to apply patch to '{patch.file_path}': {e}"
