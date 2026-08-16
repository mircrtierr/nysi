"""
Non-Interactive Text Generation CLI Executable
Run via: `python -m nysi.generate [options]`
"""

import argparse
import os
import sys
import tempfile
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.model_loader import load_model_and_tokenizer
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer
from nysi.training.checkpoint import save_training_checkpoint


def main() -> None:
    """CLI Entry Point for non-interactive text generation."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="NYSI Non-Interactive Text Generation CLI")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint .pkl")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to trained tokenizer JSON")
    parser.add_argument("--prompt", type=str, default="Explain artificial intelligence", help="Text prompt for generation")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature T > 0")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K sampling cutoff")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P / Nucleus sampling threshold")
    parser.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty factor >= 1.0")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible generation")
    parser.add_argument("--no-cache", action="store_true", help="Disable KV-cache for generation")

    args = parser.parse_args()

    temp_dir: str | None = None
    try:
        if args.checkpoint and os.path.exists(args.checkpoint):
            model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer)
        else:
            temp_dir = tempfile.mkdtemp()
            tokenizer = BPETokenizer(vocab_size=256)
            tokenizer.train([args.prompt + " artificial intelligence deep learning model corpus."], vocab_size=256)
            model = TransformerLanguageModel(vocab_size=len(tokenizer.vocab), d_model=16, num_heads=2, num_layers=1, seed=args.seed)
            ckpt_path = os.path.join(temp_dir, "gen_model.pkl")
            save_training_checkpoint(ckpt_path, model=model, optimizer=None)
            model, tokenizer = load_model_and_tokenizer(
                ckpt_path,
                tokenizer_path=None,
                default_vocab_size=len(tokenizer.vocab),
                d_model=16,
                num_heads=2,
                num_layers=1,
            )

        generator = TextGenerator(model, tokenizer)
        config = GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            do_sample=True,
            use_cache=not args.no_cache,
        )

        res = generator.generate(args.prompt, config=config)

        print("Prompt:")
        print(res.prompt_text)
        print("\nResponse:")
        print(res.generated_text)
        print("-" * 48)
        print(f"Tokens generated : {res.generated_token_count}")
        print(f"Generation time  : {res.generation_time_sec * 1000.0:.2f} ms")
        print(f"Tokens/sec       : {res.tokens_per_second:.1f} tok/s")
        print(f"Stop reason      : {res.finish_reason}")
        print("-" * 48)

    finally:
        if temp_dir and os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
