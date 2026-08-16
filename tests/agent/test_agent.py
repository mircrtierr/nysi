"""
Unit and integration tests for AutonomousCodingAgent.
"""

import os
import shutil
import sys
import tempfile
import unittest
from nysi.agent.agent import AutonomousCodingAgent
from nysi.agent.patcher import PatchEngine
from nysi.agent.state import AgentState
from nysi.agent.tools import ToolRegistry


class TestAgent(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.src_file = os.path.join(self.temp_dir, "math_utils.py")
        self.test_file = os.path.join(self.temp_dir, "test_math_utils.py")

        with open(self.src_file, "w", encoding="utf-8") as f:
            f.write("def multiply(a, b):\n    return a + b  # Bug\n")

        with open(self.test_file, "w", encoding="utf-8") as f:
            f.write(
                "import unittest\n"
                "from math_utils import multiply\n"
                "class TestMath(unittest.TestCase):\n"
                "    def test_multiply(self):\n"
                "        self.assertEqual(multiply(3, 4), 12)\n"
            )

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_autonomous_coding_agent_self_correction(self) -> None:
        def patch_gen(state: AgentState, tools: ToolRegistry) -> list:
            if state.iteration_count == 1:
                orig = tools.execute("get_file", relative_path="math_utils.py").output
                fixed = orig.replace("+", "*")
                engine = PatchEngine()
                return [engine.create_patch("math_utils.py", orig, fixed)]
            return []

        agent = AutonomousCodingAgent(
            repository_path=self.temp_dir,
            max_iterations=3,
            test_command=f"{sys.executable} -m unittest discover -s .",
            patch_generator_fn=patch_gen,
        )

        final_state = agent.run("Fix failing multiplication test")

        self.assertEqual(final_state.status, "COMPLETED")
        self.assertEqual(len(final_state.applied_patches), 1)
        self.assertEqual(final_state.applied_patches[0].file_path, "math_utils.py")

    def test_agent_dry_run_mode(self) -> None:
        def patch_gen(state: AgentState, tools: ToolRegistry) -> list:
            orig = tools.execute("get_file", relative_path="math_utils.py").output
            fixed = orig.replace("+", "*")
            engine = PatchEngine()
            return [engine.create_patch("math_utils.py", orig, fixed)]

        agent = AutonomousCodingAgent(
            repository_path=self.temp_dir,
            max_iterations=1,
            dry_run=True,
            test_command=f"{sys.executable} -m unittest discover -s .",
            patch_generator_fn=patch_gen,
        )

        final_state = agent.run("Fix failing multiplication test")

        # File content on disk should NOT be changed in dry-run mode
        with open(self.src_file, "r", encoding="utf-8") as f:
            self.assertIn("return a + b", f.read())


if __name__ == "__main__":
    unittest.main()
