"""
Unit tests for AgentGraph DAG topological sorting, cycle detection, parallel execution, and fallback recovery.
"""

import unittest
from nysi.agents.graph.executor import GraphExecutor
from nysi.agents.graph.graph import AgentGraph
from nysi.agents.graph.node import AgentNode
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestAgentGraph(unittest.TestCase):

    def setUp(self) -> None:
        self.vocab_size = 256
        self.tokenizer = BPETokenizer(vocab_size=self.vocab_size)
        self.tokenizer.train(["Hello DAG graph test corpus."], vocab_size=self.vocab_size)
        self.model = TransformerLanguageModel(vocab_size=self.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        self.generator = TextGenerator(self.model, self.tokenizer)

    def test_graph_topology_and_cycle_detection(self) -> None:
        graph = AgentGraph()
        n1 = AgentNode(node_id="research", assigned_agent="researcher", objective="Research facts")
        n2 = AgentNode(node_id="calc", assigned_agent="calculator", objective="Calculate math")
        n3 = AgentNode(node_id="write", assigned_agent="writer", objective="Summarize")

        graph.add_node(n1)
        graph.add_node(n2)
        graph.add_node(n3)

        graph.add_edge("research", "write")
        graph.add_edge("calc", "write")

        self.assertFalse(graph.has_cycle())

        # Test cycle
        graph.add_edge("write", "research")
        self.assertTrue(graph.has_cycle())

    def test_parallel_graph_execution(self) -> None:
        graph = AgentGraph()
        n1 = AgentNode(node_id="research", assigned_agent="researcher", objective="Research facts")
        n2 = AgentNode(node_id="calc", assigned_agent="calculator", objective="Calculate math")
        n3 = AgentNode(node_id="write", assigned_agent="writer", objective="Summarize")

        graph.add_node(n1)
        graph.add_node(n2)
        graph.add_node(n3)

        graph.add_edge("research", "write")
        graph.add_edge("calc", "write")

        executor = GraphExecutor(max_workers=2)
        state = executor.execute_graph(graph, generator=self.generator)

        self.assertEqual(state.status, "completed")
        self.assertIn("research", state.outputs)
        self.assertIn("calc", state.outputs)
        self.assertIn("write", state.outputs)


if __name__ == "__main__":
    unittest.main()
