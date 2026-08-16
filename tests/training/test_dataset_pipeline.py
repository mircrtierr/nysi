"""
Unit tests for DatasetPipeline (Clean, Dedup, Filter, Tokenize and Split).
"""

import unittest
from nysi.training.dataset_pipeline import DatasetPipeline


class TestDatasetPipeline(unittest.TestCase):

    def test_cleaning_and_deduplication(self) -> None:
        raw_docs = [
            "  Hello   world!  \x00\x01 ",
            "Hello world!",  # Duplicate after cleaning
            "Unique document text for testing.",
        ]

        cleaned = [DatasetPipeline.clean_text(d) for d in raw_docs]
        deduped = DatasetPipeline.deduplicate_documents(cleaned)

        self.assertEqual(len(deduped), 2)
        self.assertIn("Hello world!", deduped)

    def test_pipeline_process_and_split(self) -> None:
        raw_docs = [
            "This is sample document one for pretraining pipeline.",
            "This is sample document two for pretraining pipeline testing.",
            "This is sample document three with sufficient character length.",
        ]

        train_t, val_t, test_t, stats = DatasetPipeline.process_and_split(raw_docs, seed=42)

        self.assertGreater(stats.total_tokens_count, 0)
        self.assertEqual(len(train_t) + len(val_t) + len(test_t), stats.total_tokens_count)


if __name__ == "__main__":
    unittest.main()
