"""
NYSI Autonomous Coding Agent CLI Executable & Synthetic Demonstration
Run via: `python -m nysi.agent [repo_path] "[request]" [options]`
"""

import os
import shutil
import sys
import tempfile
from nysi.agent.agent import AutonomousCodingAgent
from nysi.agent.patcher import PatchEngine


def main() -> None:
    """CLI Entry Point for NYSI Autonomous Coding Agent."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_agent_demo()
        return

    repo_path = args[0]
    user_request = args[1] if len(args) > 1 else "Fix failing tests"

    dry_run = "--dry-run" in args
    require_approval = "--approve" in args
    verbose = "--verbose" in args

    max_iterations = 5
    if "--max-iterations" in args:
        idx = args.index("--max-iterations")
        if idx + 1 < len(args):
            max_iterations = int(args[idx + 1])

    test_command = "python -m unittest discover -s tests"
    if "--test-command" in args:
        idx = args.index("--test-command")
        if idx + 1 < len(args):
            test_command = args[idx + 1]

    agent = AutonomousCodingAgent(
        repository_path=repo_path,
        max_iterations=max_iterations,
        dry_run=dry_run,
        require_approval=require_approval,
        test_command=test_command,
    )

    print("=" * 65)
    print(" NYSI AUTONOMOUS CODING AGENT")
    print("=" * 65)
    print(f"Repository : {repo_path}")
    print(f"Request    : {user_request}")
    print(f"Dry-Run    : {dry_run}")
    print(f"Approval   : {require_approval}")
    print(f"Max Iter   : {max_iterations}")
    print("=" * 65)

    res_state = agent.run(user_request)

    print(f"\nStatus: {res_state.status}")
    if verbose:
        print("\nObservations:")
        for obs in res_state.observations:
            print(f"  {obs}")

    print(f"\nApplied Patches: {len(res_state.applied_patches)}")
    for p in res_state.applied_patches:
        print(f"  - {p.file_path}")

    print(f"Final Response : {res_state.final_response or res_state.status}")
    print("=" * 65)


def run_agent_demo() -> None:
    """Runs a complete synthetic self-correction demonstration of Autonomous Coding Agent."""
    temp_dir = tempfile.mkdtemp()
    try:
        src_dir = os.path.join(temp_dir, "src")
        tests_dir = os.path.join(temp_dir, "tests")
        os.makedirs(src_dir, exist_ok=True)
        os.makedirs(tests_dir, exist_ok=True)

        calc_py = os.path.join(src_dir, "calculator.py")
        test_calc_py = os.path.join(tests_dir, "test_calculator.py")

        # Buggy initial file: add function subtracts instead of adding!
        with open(calc_py, "w", encoding="utf-8") as f:
            f.write(
                "def add(a: int, b: int) -> int:\n"
                "    return a - b  # Bug: wrong operator\n"
            )

        with open(test_calc_py, "w", encoding="utf-8") as f:
            f.write(
                "import unittest\n"
                "from calculator import add\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            )

        # Custom patch generator for self-correction demo:
        # Iteration 1: proposes bug fix patch
        def demo_patch_generator(state: Any, tools: Any) -> list[Any]:
            if state.iteration_count == 1:
                orig_code = tools.execute("get_file", relative_path="src/calculator.py").output
                fixed_code = orig_code.replace("a - b", "a + b")
                engine = PatchEngine()
                patch = engine.create_patch("src/calculator.py", orig_code, fixed_code, "Fix subtraction operator bug in add()")
                return [patch]
            return []

        print("=" * 65)
        print(" NYSI Phase 7: Autonomous Coding Agent Demonstration")
        print("=" * 65)
        print(f"Target Repository: {temp_dir}")
        print("Initial Code State : 'def add(a, b): return a - b'")

        agent = AutonomousCodingAgent(
            repository_path=temp_dir,
            max_iterations=3,
            test_command=f"{sys.executable} -m unittest discover -s tests",
            patch_generator_fn=demo_patch_generator,
        )

        res_state = agent.run("Fix failing calculator addition test")

        print(f"\nFinal State Status : {res_state.status}")
        print(f"Total Iterations   : {res_state.iteration_count}")
        print(f"Patches Applied    : {len(res_state.applied_patches)}")

        if res_state.applied_patches:
            print("\nUnified Diff:")
            print(res_state.applied_patches[0].diff)

        print(f"Result Message     : {res_state.final_response}")
        print("=" * 65)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
