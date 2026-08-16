"""
Unit tests for DenseEmbeddingModel, SemanticIndex, Pooling, Similarity, and Hybrid RAG.
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
from nysi.embeddings.config import EmbeddingConfig
from nysi.embeddings.index import SemanticIndex
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.embeddings.pooling import cls_pooling, masked_mean_pooling, max_pooling, mean_pooling
from nysi.embeddings.similarity import cosine_similarity, dot_product_similarity, euclidean_distance
from nysi.rag.document import Document
from nysi.rag.pipeline import RAGPipeline


class TestEmbeddings(unittest.TestCase):

    def setUp(self) -> None:
        self.config = EmbeddingConfig(embedding_dim=32, hidden_dim=64, seed=42)
        self.model = DenseEmbeddingModel(self.config)

    def test_pooling_functions(self) -> None:
        emb = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        mask = np.array([1.0, 1.0], dtype=np.float64)

        mean_res = mean_pooling(emb, mask)
        np.testing.assert_array_equal(mean_res, np.array([2.0, 3.0]))

        max_res = max_pooling(emb, mask)
        np.testing.assert_array_equal(max_res, np.array([3.0, 4.0]))

        cls_res = cls_pooling(emb)
        np.testing.assert_array_equal(cls_res, np.array([1.0, 2.0]))

    def test_similarity_metrics(self) -> None:
        a = np.array([1.0, 0.0], dtype=np.float64)
        b = np.array([1.0, 0.0], dtype=np.float64)
        c = np.array([0.0, 1.0], dtype=np.float64)

        self.assertAlmostEqual(cosine_similarity(a, b), 1.0)
        self.assertAlmostEqual(cosine_similarity(a, c), 0.0)
        self.assertAlmostEqual(euclidean_distance(a, b), 0.0)

    def test_dense_embedding_model_encode(self) -> None:
        vec = self.model.encode("NYSI dense embedding test")
        self.assertEqual(vec.shape, (32,))
        norm = np.linalg.norm(vec)
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_semantic_index_search_and_persistence(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            index = SemanticIndex()
            v1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            v2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)

            index.add("doc1", v1, metadata={"title": "Doc 1"})
            index.add("doc2", v2, metadata={"title": "Doc 2"})

            res = index.search(v1, top_k=1)
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0][0], "doc1")

            # Test Save / Load
            json_path = os.path.join(temp_dir, "index.json")
            index.save(json_path)

            loaded_index = SemanticIndex()
            loaded_index.load(json_path)
            self.assertIn("doc1", loaded_index.records)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_hybrid_rag_retrieval(self) -> None:
        pipeline = RAGPipeline(embedding_model=self.model)
        docs = [
            Document(content="The NYSI memory subsystem persists user facts locally.", doc_id="doc1"),
            Document(content="The Byte-Level BPE Tokenizer processes raw UTF-8 bytes.", doc_id="doc2"),
        ]
        pipeline.ingest_documents(docs)

        results = pipeline.retriever.retrieve("NYSI memory", top_k=2, mode="hybrid")
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].chunk.doc_id, "doc1")


if __name__ == "__main__":
    unittest.main()
