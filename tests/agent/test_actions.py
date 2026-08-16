"""
Unit tests for discrete Action handlers.
"""

import os
import shutil
import tempfile
import unittest
from nysi.agent.actions import (
    InspectRepositoryAction,
    ReadFileAction,
    SearchCodeAction,
)
from nysi.agent.state import AgentState
from nysi.agent.tools import ToolRegistry


class TestActions(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.tools = ToolRegistry(self.temp_dir)
        self.state = AgentState(user_request="Inspect repo", repository_path=self.temp_dir)

        with open(os.path.join(self.temp_dir, "f.py"), "w", encoding="utf-8") as f:
            f.write("print('hello')\n")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_inspect_repository_action(self) -> None:
        action = InspectRepositoryAction()
        state = action.execute(self.state, self.tools)

        self.assertEqual(state.status, "INSPECTING")
        self.assertTrue(any("Repository Summary" in obs for obs in state.observations))

    def test_read_file_action(self) -> None:
        action = ReadFileAction("f.py")
        state = action.execute(self.state, self.tools)

        self.assertTrue(any("Read file 'f.py'" in obs for obs in state.observations))


if __name__ == "__main__":
    unittest.main()
