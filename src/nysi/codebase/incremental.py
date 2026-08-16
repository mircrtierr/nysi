"""
Incremental Indexing and File Fingerprinting using SHA-256 hashes and modification timestamps.
"""

import hashlib
import json
import os
from typing import Any
from nysi.codebase.chunker import CodeChunker
from nysi.codebase.index import CodeIndex
from nysi.codebase.parser import CodeParser
from nysi.codebase.repository import Repository, RepositoryFile


def compute_file_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception:
        return ""


class IncrementalIndexer:
    """
    Incremental Indexer managing SHA-256 file fingerprints to skip unchanged files
    and update index only for new, modified, or deleted repository files.
    """

    def __init__(self, index: CodeIndex) -> None:
        self.index = index
        self.parser = CodeParser()
        self.chunker = CodeChunker()
        self.fingerprints: dict[str, dict[str, Any]] = {}

    def load_fingerprints(self, directory_path: str) -> None:
        """Loads saved file fingerprints from disk (.nysi/fingerprints.json)."""
        fp_path = os.path.join(directory_path, "fingerprints.json")
        if os.path.exists(fp_path):
            try:
                with open(fp_path, "r", encoding="utf-8") as f:
                    self.fingerprints = json.load(f)
            except Exception:
                self.fingerprints = {}

    def save_fingerprints(self, directory_path: str) -> None:
        """Saves file fingerprints to disk (.nysi/fingerprints.json)."""
        os.makedirs(directory_path, exist_ok=True)
        fp_path = os.path.join(directory_path, "fingerprints.json")
        with open(fp_path, "w", encoding="utf-8") as f:
            json.dump(self.fingerprints, f, indent=2)

    def update_index(self, repo: Repository, nysi_dir: str) -> dict[str, int]:
        """
        Incrementally updates index based on repository scan changes.
        """
        self.load_fingerprints(nysi_dir)
        current_repo_files: dict[str, RepositoryFile] = {f.relative_path: f for f in repo.files if not f.is_binary}

        new_files: list[str] = []
        modified_files: list[str] = []
        unchanged_files: list[str] = []

        # Detect new and modified files
        new_fingerprints: dict[str, dict[str, Any]] = {}

        for rel_path, repo_file in current_repo_files.items():
            sha256 = compute_file_sha256(repo_file.absolute_path)
            try:
                mtime = os.path.getmtime(repo_file.absolute_path)
            except Exception:
                mtime = 0.0

            fp = {
                "hash": sha256,
                "size": repo_file.size_bytes,
                "mtime": mtime,
            }
            new_fingerprints[rel_path] = fp

            old_fp = self.fingerprints.get(rel_path)
            if old_fp is None:
                new_files.append(rel_path)
            elif old_fp.get("hash") != sha256 or old_fp.get("size") != repo_file.size_bytes:
                modified_files.append(rel_path)
            else:
                unchanged_files.append(rel_path)

        # Detect deleted files
        deleted_files: list[str] = [rel_path for rel_path in self.fingerprints if rel_path not in current_repo_files]

        # Process deleted files (remove old chunks)
        for rel_path in deleted_files:
            chunks_to_remove = [c.chunk_id for c in self.index.chunks if c.file_path == rel_path]
            for chunk_id in chunks_to_remove:
                self.index.remove(chunk_id)

        # Process modified files (remove old chunks first)
        for rel_path in modified_files:
            chunks_to_remove = [c.chunk_id for c in self.index.chunks if c.file_path == rel_path]
            for chunk_id in chunks_to_remove:
                self.index.remove(chunk_id)

        # Re-parse and chunk new + modified files
        files_to_process = new_files + modified_files
        for rel_path in files_to_process:
            repo_file = current_repo_files[rel_path]
            try:
                with open(repo_file.absolute_path, "r", encoding="utf-8", errors="ignore") as f:
                    code_str = f.read()

                parsed = self.parser.parse_file(code_str, rel_path, repo_file.language)
                chunks = self.chunker.chunk_file(rel_path, code_str, repo_file.language, parsed)
                for chunk in chunks:
                    self.index.add(chunk)
            except Exception:
                continue

        # Re-build TF-IDF matrix
        self.index.build_index()

        # Update saved fingerprints
        self.fingerprints = new_fingerprints
        self.save_fingerprints(nysi_dir)
        self.index.save(nysi_dir)

        return {
            "new_files": len(new_files),
            "modified_files": len(modified_files),
            "deleted_files": len(deleted_files),
            "unchanged_files": len(unchanged_files),
            "total_indexed_chunks": len(self.index.chunks),
        }
