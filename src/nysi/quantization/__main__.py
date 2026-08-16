"""
Quantization Subsystem CLI Executable
Run via: `python -m nysi.quantization [inspect | benchmark]`
"""

import sys
from nysi.nn.language_model import TransformerLanguageModel
from nysi.quantization.config import QuantizationConfig
from nysi.quantization.evaluation import evaluate_quantized_model
from nysi.quantization.quantized_model import quantize_model
from nysi.tokenizer.bpe import BPETokenizer


def inspect_quantization() -> None:
    """Displays FP32 vs INT8 vs INT4 quantization inspection metadata."""
    print("=" * 65)
    print(" NYSI Quantization Subsystem Inspection")
    print("=" * 65)

    vocab_size = 256
    d_model = 32
    num_heads = 4
    num_layers = 2

    model = TransformerLanguageModel(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        seed=42,
    )

    q_int8 = quantize_model(model, QuantizationConfig(mode="int8"))
    q_int4 = quantize_model(model, QuantizationConfig(mode="int4"))

    s8 = q_int8.stats
    s4 = q_int4.stats

    print(f"  Model Parameters      : {model.parameter_count():,}")
    print(f"  FP32 Weight Memory    : {s8.fp32_memory_bytes / 1024:.2f} KB")
    print(f"  INT8 Weight Memory    : {s8.quantized_memory_bytes / 1024:.2f} KB (Compression: {s8.compression_ratio:.2f}x)")
    print(f"  INT8 Weight MSE Error : {s8.weight_mse_error:.2e}")
    print(f"  INT4 Weight Memory    : {s4.quantized_memory_bytes / 1024:.2f} KB (Compression: {s4.compression_ratio:.2f}x)")
    print(f"  INT4 Weight MSE Error : {s4.weight_mse_error:.2e}")
    print("=" * 65)


def run_benchmark() -> None:
    """Runs FP32 vs INT8 vs INT4 quantization performance benchmark."""
    print("=" * 65)
    print(" NYSI Quantization Performance Benchmark")
    print("=" * 65)

    tokenizer = BPETokenizer(vocab_size=256)
    tokenizer.train(["Hello NYSI quantization performance evaluation benchmark corpus."], vocab_size=256)

    model = TransformerLanguageModel(vocab_size=256, d_model=32, num_heads=4, num_layers=2, seed=42)
    q_int8 = quantize_model(model, QuantizationConfig(mode="int8"))
    q_int4 = quantize_model(model, QuantizationConfig(mode="int4"))

    prompts = ["Hello NYSI", "Quantization test"]

    eval_int8 = evaluate_quantized_model(model, q_int8, tokenizer, prompts)
    eval_int4 = evaluate_quantized_model(model, q_int4, tokenizer, prompts)

    print("| Mode | Weight RAM | Compression | MSE Error | Speed (tok/s) |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    print(f"| **FP32** | {eval_int8.fp32_memory_bytes / 1024:.1f} KB | 1.00x | 0.00e+00 | {eval_int8.fp32_tok_per_sec:.1f} |")
    print(f"| **INT8** | {eval_int8.quantized_memory_bytes / 1024:.1f} KB | {eval_int8.compression_ratio:.2f}x | {eval_int8.weight_mse_error:.2e} | {eval_int8.quant_tok_per_sec:.1f} |")
    print(f"| **INT4** | {eval_int4.quantized_memory_bytes / 1024:.1f} KB | {eval_int4.compression_ratio:.2f}x | {eval_int4.weight_mse_error:.2e} | {eval_int4.quant_tok_per_sec:.1f} |")
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "inspect"):
        inspect_quantization()
    elif args[0] == "benchmark":
        run_benchmark()


if __name__ == "__main__":
    main()
