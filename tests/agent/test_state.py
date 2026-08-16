"""
Unit tests for AgentState and State Machine transitions.
"""

import unittest
from nysi.agent.state import AgentState


class TestState(unittest.TestCase):

    def test_state_initialization_and_valid_transitions(self) -> None:
        state = AgentState(user_request="Fix tests", repository_path=".")
        self.assertEqual(state.status, "IDLE")

        state.transition_to("PLANNING", "Created plan.")
        self.assertEqual(state.status, "PLANNING")
        self.assertIn("[PLANNING] Created plan.", state.observations)

        state.transition_to("COMPLETED")
        self.assertEqual(state.status, "COMPLETED")

    def test_invalid_state_transition_raises_value_error(self) -> None:
        state = AgentState(user_request="Fix tests", repository_path=".")
        with self.assertRaises(ValueError):
            state.transition_to("INVALID_STATE")


if __name__ == "__main__":
    unittest.main()
