"""
NYSI Production Inference Engine CLI Executable
Run via: `python -m nysi.inference [inspect | benchmark | demo]`
"""

import sys
import numpy as np
from nysi.inference.benchmark import InferenceBenchmark
from nysi.inference.engine import InferenceEngine
from nysi.inference.generation import GenerationConfig
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer import BPETokenizer


def inspect_model(checkpoint_path: str | None = None) -> None:
    """Displays comprehensive model architecture and inspection metadata."""
    print("=" * 65)
    print(" NYSI Model Architecture Inspection")
    print("=" * 65)

    vocab_size = 300
    d_model = 16
    num_heads = 4
    num_layers = 2
    d_ff = 64
    max_len = 128
    tie_embeddings = True

    model = TransformerLanguageModel(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        max_len=max_len,
        tie_embeddings=tie_embeddings,
        seed=42,
    )
    model.eval()

    print(f"  Model Architecture        : TransformerLanguageModel")
    print(f"  Parameter Count           : {model.parameter_count():,}")
    print(f"  Vocabulary Size           : {model.vocab_size:,}")
    print(f"  Embedding Dimension       : {model.d_model}")
    print(f"  Transformer Layers        : {model.num_layers}")
    print(f"  Attention Heads           : {model.num_heads}")
    print(f"  Feed-Forward Dimension    : {model.d_ff}")
    print(f"  Maximum Context Length    : {model.max_len}")
    print(f"  Weight Tying Enabled      : {model.tie_embeddings}")
    print(f"  Evaluation Mode           : {not model.training}")
    print(f"  Target Device / Backend   : CPU / NumPy")
    print("=" * 65)


def run_inference_demo() -> None:
    """Runs a complete demonstration of NYSI Custom Inference Engine with KV-cache and sampling strategies."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 65)
    print(" NYSI Phase 11: Production Inference Engine Demonstration")
    print("=" * 65)

    corpus = "Hello NYSI deep learning transformer language model architecture corpus!"
    tokenizer = BPETokenizer(vocab_size=100)
    tokenizer.train(corpus)

    model = TransformerLanguageModel(
        vocab_size=len(tokenizer.vocab),
        d_model=16,
        num_heads=4,
        num_layers=2,
        d_ff=64,
        max_len=128,
        seed=42,
    )

    engine = InferenceEngine(model, tokenizer)
    prompt = "Hello NYSI"

    config = GenerationConfig(
        max_new_tokens=15,
        temperature=0.8,
        top_k=40,
        top_p=0.95,
        repetition_penalty=1.1,
        seed=42,
        use_cache=True,
    )

    res = engine.generate(prompt, config=config)

    # 1. Greedy Determinism check
    greedy_1 = engine.generate_greedy(prompt, max_new_tokens=10, use_cache=True)
    greedy_2 = engine.generate_greedy(prompt, max_new_tokens=10, use_cache=True)
    greedy_pass = greedy_1 == greedy_2

    # 2. Seed Reproducibility check
    sample_1 = engine.generate(prompt, config=config)
    sample_2 = engine.generate(prompt, config=config)
    seed_pass = sample_1.generated_tokens == sample_2.generated_tokens

    # 3. KV-Cache Numerical Equivalence check
    uncached_res = engine.generate(prompt, config=GenerationConfig(max_new_tokens=15, do_sample=False, use_cache=False))
    cached_res = engine.generate(prompt, config=GenerationConfig(max_new_tokens=15, do_sample=False, use_cache=True))
    cache_pass = uncached_res.generated_tokens == cached_res.generated_tokens

    print("1. Generation Results:")
    print(f"   Prompt Text        : '{prompt}'")
    print(f"   Prompt Token Count : {res.prompt_token_count}")
    print(f"   Generated Tokens   : {res.generated_tokens}")
    print(f"   Generation Time    : {res.generation_time_sec * 1000.0:.2f} ms")
    print(f"   Tokens / Second    : {res.tokens_per_second:.1f} tok/s")
    print(f"   Finish Reason      : {res.finish_reason}")

    print("\n2. Verification Checks:")
    print(f"   Greedy Determinism PASS   : {greedy_pass}")
    print(f"   Seed Reproducibility PASS : {seed_pass}")
    print(f"   KV-Cache Equivalence PASS : {cache_pass}")
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_inference_demo()
    elif args[0] == "inspect":
        ckpt = args[1] if len(args) > 1 else None
        inspect_model(ckpt)
    elif args[0] == "benchmark":
        results = InferenceBenchmark.run_suite()
        print(InferenceBenchmark.format_results_table(results))


if __name__ == "__main__":
    main()
