"""
Comprehensive Integration Tests for NYSI Phase 13 Subsystems.
"""

import unittest
from nysi.agents.coordinator import AgentCoordinator
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.speculative import SpeculativeDecoder
from nysi.memory.memory import MemoryManager
from nysi.nn.language_model import TransformerLanguageModel
from nysi.rag.document import Document
from nysi.rag.pipeline import RAGPipeline
from nysi.tokenizer.bpe import BPETokenizer
from nysi.tools.builtin import register_builtin_tools
from nysi.tools.registry import ToolRegistry


class TestPhase13Integration(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab_size = 256
        cls.tokenizer = BPETokenizer(vocab_size=cls.vocab_size)
        cls.tokenizer.train(["Hello phase 13 integration test corpus."], vocab_size=cls.vocab_size)

        cls.target_model = TransformerLanguageModel(
            vocab_size=cls.vocab_size, d_model=32, num_heads=4, num_layers=2, seed=42
        )
        cls.draft_model = TransformerLanguageModel(
            vocab_size=cls.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42
        )
        cls.generator = TextGenerator(cls.target_model, cls.tokenizer)

        cls.embedding_model = DenseEmbeddingModel()
        cls.rag_pipeline = RAGPipeline(embedding_model=cls.embedding_model)
        cls.rag_pipeline.ingest_documents([
            Document(content="NYSI memory subsystem persists user facts locally.", doc_id="doc1"),
            Document(content="Byte-Level BPE Tokenizer processes raw UTF-8 bytes.", doc_id="doc2"),
        ])

        cls.tool_registry = ToolRegistry()
        register_builtin_tools(cls.tool_registry)

        cls.memory_mgr = MemoryManager()
        cls.memory_mgr.remember("User prefers Python programming language.")

        cls.coordinator = AgentCoordinator()

    def test_hybrid_rag_integration(self) -> None:
        res = self.rag_pipeline.retriever.retrieve("NYSI memory", top_k=2, mode="hybrid")
        self.assertGreater(len(res), 0)
        self.assertEqual(res[0].chunk.doc_id, "doc1")

    def test_multi_agent_coordination_pipeline(self) -> None:
        obj = "Research NYSI memory and calculate 1234 * 5678"
        out = self.coordinator.coordinate(
            objective=obj,
            generator=self.generator,
            rag_pipeline=self.rag_pipeline,
            tool_registry=self.tool_registry,
            memory_mgr=self.memory_mgr,
        )

        self.assertIn("[RESEARCHER]", out)
        self.assertIn("[CALCULATOR]", out)
        self.assertIn("[WRITER]", out)

    def test_speculative_decoding_pipeline(self) -> None:
        decoder = SpeculativeDecoder(
            target_model=self.target_model,
            draft_model=self.draft_model,
            tokenizer=self.tokenizer,
        )
        cfg = GenerationConfig(max_new_tokens=8, do_sample=False, seed=42)
        gen_res, metrics = decoder.generate_speculative("Hello", config=cfg, draft_length=2)

        self.assertGreater(gen_res.generated_token_count, 0)
        self.assertGreaterEqual(metrics.acceptance_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
