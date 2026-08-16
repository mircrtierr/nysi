"""
Unit tests for Multi-Agent Orchestration Engine: Planner, Executor, Coordinator, Tool Filtering.
"""

import unittest
from nysi.agents.coordinator import AgentCoordinator
from nysi.agents.planner import AgentPlanner
from nysi.agents.schema import AgentCapability, AgentDefinition
from nysi.agents.task import AgentTask
from nysi.agents.tools import AgentToolFilter
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer
from nysi.tools.schema import ToolCall


class TestAgents(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello agent test corpus."], vocab_size=self.vocab_size)
        self.model = TransformerLanguageModel(vocab_size=self.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        self.generator = TextGenerator(self.model, self.tokenizer)
        self.coordinator = AgentCoordinator()

    def test_task_planner(self) -> None:
        obj = "Research NYSI tokenizer architecture, calculate vocab statistics, and summarize."
        tasks = AgentPlanner.plan_tasks(obj, self.coordinator.agents)

        self.assertGreater(len(tasks), 0)
        agents_assigned = [t.assigned_agent for t in tasks]
        self.assertIn("researcher", agents_assigned)
        self.assertIn("calculator", agents_assigned)
        self.assertIn("writer", agents_assigned)

    def test_tool_filter_permissions(self) -> None:
        agent_restricted = AgentDefinition(
            name="restricted",
            description="Restricted Agent",
            system_prompt="",
            capabilities=AgentCapability(can_use_tools=True),
            allowed_tools=["calculator"],
        )

        call_calc = ToolCall(tool_name="calculator", arguments={"expression": "1+1"})
        call_time = ToolCall(tool_name="current_time", arguments={})

        self.assertTrue(AgentToolFilter.is_tool_allowed(agent_restricted, "calculator"))
        self.assertFalse(AgentToolFilter.is_tool_allowed(agent_restricted, "current_time"))

    def test_coordinator_end_to_end(self) -> None:
        obj = "Summarize NYSI tokenizer"
        output = self.coordinator.coordinate(obj, generator=self.generator)

        self.assertIn("[RESEARCHER]", output)
        self.assertIn("[WRITER]", output)


if __name__ == "__main__":
    unittest.main()
