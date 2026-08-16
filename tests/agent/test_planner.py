"""
Unit tests for AgentPlanner.
"""

import unittest
from nysi.agent.planner import AgentPlanner


class TestPlanner(unittest.TestCase):

    def test_planner_creates_structured_steps(self) -> None:
        planner = AgentPlanner()
        plan = planner.create_plan("Fix failing registration tests")
        self.assertIsInstance(plan, list)
        self.assertGreater(len(plan), 5)
        self.assertTrue(any("Inspect" in step for step in plan))
        self.assertTrue(any("Retrieve" in step for step in plan))


if __name__ == "__main__":
    unittest.main()
