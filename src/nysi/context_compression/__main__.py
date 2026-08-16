"""
Context Compression CLI Entry Point
Run via: `python -m nysi.context_compression [demo | benchmark]`
"""

import sys
from nysi.context_compression.compressor import ContextCompressor
from nysi.context_compression.importance import ContextSegment


def run_demo() -> None:
    """Executes dynamic context compression demonstration."""
    print("=" * 65)
    print(" NYSI Dynamic Context Compression & System Prompt Preservation Demo")
    print("=" * 65)

    segments = [
        ContextSegment(text="You are NYSI, a helpful AI assistant.", role="system", recency_index=0),
        ContextSegment(text="User: What is the BPE Tokenizer?", role="user", recency_index=1),
        ContextSegment(text="Assistant: Byte-Level BPE Tokenizer processes raw UTF-8 text.", role="assistant", recency_index=2),
        ContextSegment(text="User: Tell me more about memory.", role="user", recency_index=3),
    ]

    compressor = ContextCompressor(target_max_tokens=25)
    res = compressor.compress(segments, query="memory")

    print(f"  Original Tokens Estimate   : {res.original_token_estimate}")
    print(f"  Compressed Tokens Estimate : {res.compressed_token_estimate}")
    print(f"  Compression Ratio          : {res.compression_ratio:.2f}x")
    print(f"  System Prompt Preserved    : {res.system_prompt_preserved}")
    print("\n  Compressed Output Context Segments:")
    for i, s in enumerate(res.compressed_segments, 1):
        print(f"    [{i}] ({s.role}) {s.text}")
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo", "benchmark"):
        run_demo()


if __name__ == "__main__":
    main()
