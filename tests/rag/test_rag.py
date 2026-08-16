"""
Unit tests for RAG Subsystem: Document, Chunker, DocumentIndex, Retriever, RAGContext, RAGPipeline.
"""

import unittest
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.rag.chunker import Chunker
from nysi.rag.document import Document
from nysi.rag.index import DocumentIndex
from nysi.rag.pipeline import RAGPipeline
from nysi.rag.retriever import Retriever
from nysi.tokenizer.bpe import BPETokenizer


class TestRAG(unittest.TestCase):

    def setUp(self) -> None:
        self.doc1 = Document(content="The NYSI Byte-Level BPE Tokenizer converts text into subwords.", source="tokenizer_doc")
        self.doc2 = Document(content="The NYSI KV-Cache stores key and value states for fast autoregressive generation.", source="kv_cache_doc")
        self.doc3 = Document(content="Supervised Fine-Tuning SFT and Direct Preference Optimization DPO align models.", source="alignment_doc")

    def test_document_and_chunker(self) -> None:
        chunker = Chunker(chunk_size=30, chunk_overlap=10)
        chunks = chunker.chunk_document(self.doc1)
        self.assertGreater(len(chunks), 0)
        self.assertEqual(chunks[0].doc_id, self.doc1.doc_id)

    def test_document_index_and_retriever(self) -> None:
        index = DocumentIndex()
        chunker = Chunker(chunk_size=100, chunk_overlap=10)
        chunks = chunker.chunk_document(self.doc1) + chunker.chunk_document(self.doc2)
        index.add_chunks(chunks)

        retriever = Retriever(index)
        results = retriever.retrieve("tokenizer", top_k=2)

        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].rank, 1)
        self.assertIn("tokenizer", results[0].chunk.content.lower())

    def test_rag_pipeline_end_to_end(self) -> None:
        vocab_size = 256
        tokenizer = BPETokenizer(vocab_size=vocab_size)
        tokenizer.train(["The NYSI Byte-Level BPE Tokenizer converts text into subwords."], vocab_size=vocab_size)
        model = TransformerLanguageModel(vocab_size=vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        generator = TextGenerator(model, tokenizer)

        pipeline = RAGPipeline()
        pipeline.ingest_documents([self.doc1, self.doc2, self.doc3])

        cfg = GenerationConfig(max_new_tokens=5, seed=42)
        res = pipeline.generate_rag_response("What does the NYSI tokenizer do?", generator=generator, config=cfg)

        self.assertEqual(res.query, "What does the NYSI tokenizer do?")
        self.assertGreater(len(res.rag_context.results), 0)
        self.assertGreater(res.metrics.retrieval_latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
