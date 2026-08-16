"""
CLI Entry Point for NYSI Interactive Chat Application
Run via: `python -m nysi.chat [options]`
"""

import argparse
import os
import sys
import tempfile
from nysi.chat.chat import run_chat_loop
from nysi.chat.session import ChatSession
from nysi.inference.context import ContextManager
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.model_loader import load_model_and_tokenizer
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer
from nysi.training.checkpoint import save_training_checkpoint


def main() -> None:
    """CLI Entry Point for python -m nysi.chat."""
    parser = argparse.ArgumentParser(description="NYSI Interactive Conversational Chat")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint .pkl")
    parser.add_argument("--tokenizer", type=str, default=None, help="Path to trained tokenizer JSON")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature T > 0")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K sampling cutoff")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P / Nucleus sampling threshold")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum number of new tokens per turn")
    parser.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty factor >= 1.0")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible generation")
    parser.add_argument("--system", type=str, default="You are NYSI, a helpful, intelligent AI assistant.", help="System prompt")
    parser.add_argument("--no-stream", action="store_true", help="Disable token-by-token streaming output")
    parser.add_argument("--context-policy", type=str, default="truncate_oldest", choices=["truncate_oldest", "truncate_middle", "reject"], help="Context truncation policy")

    args = parser.parse_args()

    temp_dir: str | None = None
    try:
        if args.checkpoint and os.path.exists(args.checkpoint):
            model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer)
        else:
            # Synthetic default model for demonstration
            temp_dir = tempfile.mkdtemp()
            tokenizer = BPETokenizer(vocab_size=256)
            tokenizer.train(["Hello world NYSI AI assistant synthetic training corpus."], vocab_size=256)
            model = TransformerLanguageModel(vocab_size=len(tokenizer.vocab), d_model=16, num_heads=2, num_layers=1, seed=args.seed)
            ckpt_path = os.path.join(temp_dir, "synthetic_model.pkl")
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
        context_mgr = ContextManager(max_context_length=model.max_len, reserve_headroom=args.max_new_tokens, truncation_policy=args.context_policy)
        session = ChatSession(system_prompt=args.system, context_manager=context_mgr)

        gen_config = GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            do_sample=True,
            use_cache=True,
        )

        run_chat_loop(session, generator, gen_config, stream=not args.no_stream)

    finally:
        if temp_dir and os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
