"""
Comprehensive Integration Tests for NYSI Phase 14 Subsystems.
"""

import unittest
import numpy as np
from nysi.agents.graph.executor import GraphExecutor
from nysi.agents.graph.graph import AgentGraph
from nysi.agents.graph.node import AgentNode
from nysi.context_compression.compressor import ContextCompressor
from nysi.context_compression.importance import ContextSegment
from nysi.distributed.coordinator import DistributedCoordinator
from nysi.distributed.tensor_parallel import TensorParallelLinear
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.speculative import SpeculativeDecoder
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class TestPhase14Integration(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab_size = 256
        cls.tokenizer = BPETokenizer(vocab_size=cls.vocab_size)
        cls.tokenizer.train(["Hello phase 14 integration test corpus."], vocab_size=cls.vocab_size)

        cls.target_model = TransformerLanguageModel(
            vocab_size=cls.vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42
        )
        cls.draft_model = TransformerLanguageModel(
            vocab_size=cls.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42
        )
        cls.generator = TextGenerator(cls.target_model, cls.tokenizer)

    def test_tensor_parallel_numerical_equivalence_integration(self) -> None:
        layer = TensorParallelLinear(in_features=32, out_features=64, partition_mode="column", world_size=4, rank=0)
        x = np.random.randn(2, 32)
        err = layer.verify_numerical_equivalence(x)
        self.assertLess(err, 1e-5)

    def test_context_compressor_integration(self) -> None:
        comp = ContextCompressor(target_max_tokens=15)
        segs = [
            ContextSegment(text="You are NYSI system prompt.", role="system", recency_index=0),
            ContextSegment(text="User question about context compression.", role="user", recency_index=1),
        ]
        res = comp.compress(segs, max_tokens=15)
        self.assertTrue(res.system_prompt_preserved)

    def test_parallel_agent_dag_integration(self) -> None:
        graph = AgentGraph()
        n1 = AgentNode(node_id="research", assigned_agent="researcher", objective="Research facts")
        n2 = AgentNode(node_id="calc", assigned_agent="calculator", objective="Calculate 1+1")
        n3 = AgentNode(node_id="write", assigned_agent="writer", objective="Summarize")
        graph.add_node(n1)
        graph.add_node(n2)
        graph.add_node(n3)
        graph.add_edge("research", "write")
        graph.add_edge("calc", "write")

        executor = GraphExecutor(max_workers=2)
        state = executor.execute_graph(graph, generator=self.generator)
        self.assertEqual(state.status, "completed")
        self.assertIn("write", state.outputs)

    def test_distributed_speculative_integration(self) -> None:
        decoder = SpeculativeDecoder(
            target_model=self.target_model,
            draft_model=self.draft_model,
            tokenizer=self.tokenizer,
        )
        cfg = GenerationConfig(max_new_tokens=5, do_sample=False, seed=42)
        gen_res, metrics = decoder.generate_speculative("Parallel test", config=cfg, draft_length=2)

        self.assertGreater(gen_res.generated_token_count, 0)
        self.assertGreater(metrics.total_draft_tokens_proposed, 0)


if __name__ == "__main__":
    unittest.main()
