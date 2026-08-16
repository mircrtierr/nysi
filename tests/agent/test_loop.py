"""
Unit tests for AgentLoop execution and iteration limits.
"""

import os
import shutil
import sys
import tempfile
import unittest
from nysi.agent.loop import AgentLoop
from nysi.agent.patcher import PatchEngine
from nysi.agent.state import AgentState
from nysi.agent.tools import ToolRegistry


class TestLoop(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.src_file = os.path.join(self.temp_dir, "calc.py")
        self.test_file = os.path.join(self.temp_dir, "test_calc.py")

        with open(self.src_file, "w", encoding="utf-8") as f:
            f.write("def add(a, b):\n    return a - b  # Bug\n")

        with open(self.test_file, "w", encoding="utf-8") as f:
            f.write(
                "import unittest\n"
                "from calc import add\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n"
            )

        self.tools = ToolRegistry(self.temp_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_loop_self_correction_and_completion(self) -> None:
        def patch_gen(state: AgentState, tools: ToolRegistry) -> list:
            if state.iteration_count == 1:
                orig = tools.execute("get_file", relative_path="calc.py").output
                fixed = orig.replace("-", "+")
                engine = PatchEngine()
                return [engine.create_patch("calc.py", orig, fixed)]
            return []

        loop = AgentLoop(
            tools=self.tools,
            test_command=f"{sys.executable} -m unittest discover -s .",
            patch_generator_fn=patch_gen,
        )

        state = AgentState(user_request="Fix test", repository_path=self.temp_dir, max_iterations=3)
        final_state = loop.run(state)

        self.assertEqual(final_state.status, "COMPLETED")
        self.assertEqual(final_state.iteration_count, 1)

    def test_loop_max_iterations_failure(self) -> None:
        # No patch generator provided -> tests keep failing -> max iterations reached
        loop = AgentLoop(
            tools=self.tools,
            test_command=f"{sys.executable} -m unittest discover -s .",
        )

        state = AgentState(user_request="Fix test", repository_path=self.temp_dir, max_iterations=2)
        final_state = loop.run(state)

        self.assertEqual(final_state.status, "FAILED")
        self.assertEqual(final_state.iteration_count, 2)


if __name__ == "__main__":
    unittest.main()
