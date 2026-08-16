"""
Dense Semantic Embeddings CLI Executable
Run via: `python -m nysi.embeddings [inspect | embed | search | benchmark | evaluate]`
"""

import sys
from nysi.embeddings.config import EmbeddingConfig
from nysi.embeddings.evaluation import evaluate_embedding_model
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.rag.document import Document


def inspect_embeddings() -> None:
    """Displays Dense Embedding Model configuration and parameters."""
    print("=" * 65)
    print(" NYSI Dense Semantic Embedding Subsystem Inspection")
    print("=" * 65)

    config = EmbeddingConfig()
    model = DenseEmbeddingModel(config)

    print(f"  Embedding Dimension  : {config.embedding_dim}")
    print(f"  Hidden Dimension     : {config.hidden_dim}")
    print(f"  Max Sequence Length  : {config.max_sequence_length}")
    print(f"  Pooling Strategy     : {config.pooling_strategy}")
    print(f"  L2 Normalization     : {config.normalization}")
    print(f"  Vocabulary Size      : {config.vocab_size}")
    print("=" * 65)


def run_benchmark() -> None:
    """Runs Lexical vs Semantic vs Hybrid retrieval evaluation benchmark."""
    print("=" * 65)
    print(" NYSI Retrieval Mode Benchmark (Lexical vs Semantic vs Hybrid)")
    print("=" * 65)

    model = DenseEmbeddingModel()
    corpus = [
        Document(content="The NYSI memory subsystem persists user facts locally.", doc_id="doc1"),
        Document(content="The BPE tokenizer splits raw text into subwords.", doc_id="doc2"),
    ]
    queries = ["How does NYSI remember information?", "tokenizer subwords"]
    ground_truth = {
        "How does NYSI remember information?": "doc1",
        "tokenizer subwords": "doc2",
    }

    eval_lex = evaluate_embedding_model(model, queries, corpus, ground_truth, mode="lexical")
    eval_sem = evaluate_embedding_model(model, queries, corpus, ground_truth, mode="semantic")
    eval_hyb = evaluate_embedding_model(model, queries, corpus, ground_truth, mode="hybrid")

    print("| Mode | Recall@K | Precision@K | MRR | Latency (ms) | Avg Cos Sim |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    print(f"| **Lexical** | {eval_lex.recall_at_k:.2f} | {eval_lex.precision_at_k:.2f} | {eval_lex.mrr:.2f} | {eval_lex.retrieval_latency_ms:.3f} ms | {eval_lex.avg_cosine_similarity:.4f} |")
    print(f"| **Semantic** | {eval_sem.recall_at_k:.2f} | {eval_sem.precision_at_k:.2f} | {eval_sem.mrr:.2f} | {eval_sem.retrieval_latency_ms:.3f} ms | {eval_sem.avg_cosine_similarity:.4f} |")
    print(f"| **Hybrid** | {eval_hyb.recall_at_k:.2f} | {eval_hyb.precision_at_k:.2f} | {eval_hyb.mrr:.2f} | {eval_hyb.retrieval_latency_ms:.3f} ms | {eval_hyb.avg_cosine_similarity:.4f} |")
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "inspect"):
        inspect_embeddings()
    elif args[0] in ("benchmark", "evaluate"):
        run_benchmark()


if __name__ == "__main__":
    main()
