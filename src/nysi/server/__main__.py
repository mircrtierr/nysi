"""
Production HTTP API Server CLI Entry Point
Run via: `python -m nysi.server [--host 127.0.0.1] [--port 8080]`
"""

import argparse
import sys
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.server.server import NysiServer
from nysi.tokenizer.bpe import BPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="NYSI Production HTTP API Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")

    args = parser.parse_args()

    vocab_size = 256
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train(["Hello NYSI HTTP server synthetic training corpus."], vocab_size=vocab_size)
    model = TransformerLanguageModel(vocab_size=vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
    generator = TextGenerator(model, tokenizer)

    print("=" * 65)
    print(" NYSI Production HTTP API Server (Zero External Web Frameworks)")
    print("=" * 65)
    print(f"  Listening Address : http://{args.host}:{args.port}")
    print("  Endpoints:")
    print("    GET  /v1/health")
    print("    GET  /v1/models")
    print("    GET  /v1/stats")
    print("    POST /v1/generate")
    print("    POST /v1/chat/completions (SSE streaming supported)")
    print("=" * 65)

    server = NysiServer((args.host, args.port), generator)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NYSI Server.")
        server.server_close()


if __name__ == "__main__":
    main()
