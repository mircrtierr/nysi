"""
Unit and integration tests for CodebaseQueryEngine.
"""

import unittest
from nysi.codebase.chunker import CodeChunk
from nysi.codebase.index import CodeIndex
from nysi.codebase.query import CodebaseQueryEngine
from nysi.inference.engine import InferenceEngine
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer import BPETokenizer


class TestQuery(unittest.TestCase):

    def setUp(self) -> None:
        self.index = CodeIndex()

        c1 = CodeChunk(
            chunk_id="c1",
            file_path="app/auth.py",
            language="python",
            symbol_name="login",
            symbol_type="function",
            start_line=1,
            end_line=5,
            parent_symbol=None,
            source_code="def login(user, pwd):\n    return True",
        )
        self.index.add(c1)
        self.index.build_index()

        self.query_engine = CodebaseQueryEngine(self.index)

    def test_query_engine_retrieval(self) -> None:
        results = self.query_engine.retrieve("login function", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.symbol_name, "login")

    def test_query_engine_context_building(self) -> None:
        context = self.query_engine.build_context("How to login?", top_k=1)
        self.assertIn("SYSTEM CONTEXT:", context)
        self.assertIn("app/auth.py:1-5", context)

    def test_query_engine_with_model_inference_integration(self) -> None:
        corpus = "SYSTEM CONTEXT RELEVANT CODE USER QUESTION login"
        tokenizer = BPETokenizer(vocab_size=100)
        tokenizer.train(corpus)

        model = TransformerLanguageModel(
            vocab_size=len(tokenizer.vocab),
            d_model=16,
            num_heads=4,
            num_layers=2,
            seed=42,
        )
        inference_engine = InferenceEngine(model, tokenizer)

        engine_with_model = CodebaseQueryEngine(
            index=self.index,
            inference_engine=inference_engine,
        )

        res = engine_with_model.answer("login", max_new_tokens=5, do_sample=False)
        self.assertIsNotNone(res["answer"])
        self.assertEqual(len(res["results"]), 1)


if __name__ == "__main__":
    unittest.main()
