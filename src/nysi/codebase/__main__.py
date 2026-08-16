"""
NYSI Codebase Intelligence CLI Executable & Synthetic Demonstration
Run via: `python -m nysi.codebase [command] [repo_path] [args]`
"""

import os
import shutil
import sys
import tempfile
from nysi.codebase.chunker import CodeChunker
from nysi.codebase.incremental import IncrementalIndexer
from nysi.codebase.index import CodeIndex
from nysi.codebase.parser import CodeParser
from nysi.codebase.query import CodebaseQueryEngine
from nysi.codebase.repository import RepositoryScanner


def main() -> None:
    """CLI Entry Point for NYSI Codebase Intelligence."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_codebase_demo()
        return

    command = args[0].lower()
    repo_path = args[1] if len(args) > 1 else "."

    if command == "scan":
        scanner = RepositoryScanner(repo_path)
        repo = scanner.scan()
        summary = repo.summary()

        print("=" * 60)
        print(" NYSI Codebase Intelligence — Repository Scan")
        print("=" * 60)
        print(f"Root Directory  : {repo.root_path}")
        print(f"Total Files     : {summary['total_files']}")
        print(f"Total Directories: {summary['total_directories']}")
        print(f"Total Lines     : {summary['total_lines']}")
        print(f"Total Size Bytes: {summary['total_size_bytes']}")
        print("\nLanguages:")
        for lang, count in summary["languages"].items():
            print(f"  {lang:<15}: {count}")
        print("=" * 60)

    elif command in ("index", "search", "symbols", "ask"):
        scanner = RepositoryScanner(repo_path)
        repo = scanner.scan()
        index = CodeIndex()
        nysi_dir = os.path.join(repo_path, ".nysi")

        incremental = IncrementalIndexer(index)
        stats = incremental.update_index(repo, nysi_dir)

        if command == "index":
            print("=" * 60)
            print(" NYSI Codebase Intelligence — Index Status")
            print("=" * 60)
            print(f"New Files       : {stats['new_files']}")
            print(f"Modified Files  : {stats['modified_files']}")
            print(f"Deleted Files   : {stats['deleted_files']}")
            print(f"Unchanged Files : {stats['unchanged_files']}")
            print(f"Total Chunks    : {stats['total_indexed_chunks']}")
            print("=" * 60)

        elif command == "symbols":
            parser = CodeParser()
            classes = 0
            functions = 0
            methods = 0

            for f in repo.files:
                if f.language == "python":
                    try:
                        with open(f.absolute_path, "r", encoding="utf-8", errors="ignore") as file_obj:
                            code = file_obj.read()
                        parsed = parser.parse_file(code, f.relative_path, f.language)
                        for sym in parsed.symbols:
                            if sym.symbol_type == "class":
                                classes += 1
                            elif sym.symbol_type == "function":
                                functions += 1
                            elif sym.symbol_type == "method":
                                methods += 1
                    except Exception:
                        pass

            print("=" * 60)
            print(" NYSI Codebase Intelligence — Symbol Extractor")
            print("=" * 60)
            print(f"Repository: {repo_path}")
            print(f"Classes   : {classes}")
            print(f"Functions : {functions}")
            print(f"Methods   : {methods}")
            print("=" * 60)

        elif command in ("search", "ask"):
            query_str = " ".join(args[2:]) if len(args) > 2 else "attendance"
            query_engine = CodebaseQueryEngine(index)
            results = query_engine.retrieve(query_str, top_k=5)

            print("=" * 60)
            print(" NYSI Codebase Intelligence — Code Retrieval")
            print("=" * 60)
            print(f"Query: '{query_str}'")
            print("\nTop Results:")

            for res in results:
                print(f"\n[{res.rank}] {res.chunk.file_path}:{res.chunk.start_line}-{res.chunk.end_line}")
                print(f"    score: {res.score:.4f}")
                print(f"    reason: {res.reason}")

            print("=" * 60)


def run_codebase_demo() -> None:
    """Runs a complete synthetic repository demonstration of Codebase Intelligence."""
    temp_dir = tempfile.mkdtemp()
    try:
        app_dir = os.path.join(temp_dir, "app")
        models_dir = os.path.join(app_dir, "models")
        controllers_dir = os.path.join(app_dir, "controllers")
        services_dir = os.path.join(app_dir, "services")

        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(controllers_dir, exist_ok=True)
        os.makedirs(services_dir, exist_ok=True)

        student_py = os.path.join(models_dir, "student.py")
        with open(student_py, "w", encoding="utf-8") as f:
            f.write(
                '"""Student data model."""\n\n'
                "class Student:\n"
                '    """Represents a student record."""\n'
                "    def __init__(self, student_id: int, name: str):\n"
                "        self.student_id = student_id\n"
                "        self.name = name\n\n"
                "    def get_student_info(self) -> str:\n"
                "        return f'Student {self.student_id}: {self.name}'\n"
            )

        attendance_py = os.path.join(controllers_dir, "attendance.py")
        with open(attendance_py, "w", encoding="utf-8") as f:
            f.write(
                '"""Attendance controller module."""\n\n'
                "class AttendanceController:\n"
                '    """Handles student attendance record endpoints."""\n'
                "    def record_attendance(self, student_id: int, status: str) -> bool:\n"
                "        print(f'Recording attendance for {student_id}: {status}')\n"
                "        return True\n"
            )

        attendance_service_py = os.path.join(services_dir, "attendance_service.py")
        with open(attendance_service_py, "w", encoding="utf-8") as f:
            f.write(
                '"""Attendance service layer."""\n\n'
                "def mark_student_present(student_id: int) -> bool:\n"
                '    """Marks student attendance as present in database."""\n'
                "    return True\n"
            )

        print("=" * 60)
        print(" NYSI Phase 6: Codebase Intelligence Demonstration")
        print("=" * 60)

        # 1. Repository Scanning
        scanner = RepositoryScanner(temp_dir)
        repo = scanner.scan()
        summary = repo.summary()

        print("1. Repository Scan:")
        print(f"   Total Files      : {summary['total_files']}")
        print(f"   Total Directories: {summary['total_directories']}")
        print(f"   Languages        : {summary['languages']}")

        # 2. Parsing & Chunking & Indexing
        index = CodeIndex()
        incremental = IncrementalIndexer(index)
        nysi_dir = os.path.join(temp_dir, ".nysi")
        stats = incremental.update_index(repo, nysi_dir)

        print("\n2. Code Indexing:")
        print(f"   Indexed Chunks   : {stats['total_indexed_chunks']}")

        # 3. Query Retrieval
        query_engine = CodebaseQueryEngine(index)
        question = "Where is student attendance recorded?"
        results = query_engine.retrieve(question, top_k=3)

        print(f"\n3. Query Retrieval: '{question}'")
        print("   Top Results:")
        for res in results:
            sym_info = f" ({res.chunk.symbol_type} {res.chunk.symbol_name})" if res.chunk.symbol_name else ""
            print(f"   [{res.rank}] {res.chunk.file_path}:{res.chunk.start_line}-{res.chunk.end_line}{sym_info}")
            print(f"       score : {res.score:.4f}")
            print(f"       reason: {res.reason}")

        # 4. Context Window Construction
        context = query_engine.build_context(question, top_k=2)
        print("\n4. Formatted Context Window (First 300 chars):")
        print("   " + repr(context[:300]) + "...")

        print("=" * 60)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
