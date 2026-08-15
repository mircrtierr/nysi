"""
NYSI Neural Network & Language Model Demonstration Executable
Run via: `python -m nysi.nn`
"""

import numpy as np
from nysi.nn import (
    CrossEntropyLoss,
    Embedding,
    FeedForwardNetwork,
    GELU,
    LanguageModelHead,
    LayerNorm,
    Linear,
    MSELoss,
    MultiHeadSelfAttention,
    SGD,
    ScaledDotProductAttention,
    Sequential,
    SinusoidalPositionalEncoding,
    Softmax,
    Tanh,
    TransformerBlock,
    TransformerLanguageModel,
    TransformerStack,
    check_gradient,
)
from nysi.tokenizer import BPETokenizer


def run_xor_demo() -> None:
    """Runs a complete XOR training demonstration using scratch-built neural network components."""
    print("=" * 65)
    print(" NYSI Phase 2: Neural Network Fundamentals — XOR Training")
    print("=" * 65)

    X = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ], dtype=np.float64)

    Y = np.array([0, 1, 1, 0], dtype=int)

    np.random.seed(42)
    model = Sequential([
        Linear(2, 8, seed=42),
        Tanh(),
        Linear(8, 2, seed=43),
        Softmax(),
    ])

    loss_fn = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=1.0)

    passed_grad_check, errors = check_gradient(model, loss_fn, X, Y)
    print("Gradient Check Verification (Finite Difference vs Analytical):")
    print(f"  Passed          : {passed_grad_check}")
    print(f"  Max Rel Error   : {max(errors):.2e}")
    print("=" * 65)

    epochs = 1000
    initial_loss = loss_fn.forward(model.forward(X), Y)
    print(f"Initial Loss (Epoch 0): {initial_loss:.6f}\n")

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        predictions = model.forward(X)
        loss = loss_fn.forward(predictions, Y)

        grad_loss = loss_fn.backward()
        model.backward(grad_loss)
        optimizer.step()

        if epoch % 200 == 0 or epoch == epochs:
            print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss:.6f}")

    final_preds = model.forward(X)
    predicted_classes = np.argmax(final_preds, axis=1)
    accuracy = np.mean(predicted_classes == Y) * 100.0

    print("\n" + "=" * 65)
    print(" XOR Predictions After Training:")
    print("=" * 65)
    for i in range(len(X)):
        input_pair = X[i]
        expected = Y[i]
        predicted = predicted_classes[i]
        prob_0 = final_preds[i, 0]
        prob_1 = final_preds[i, 1]
        print(
            f" Input: [{input_pair[0]:.0f}, {input_pair[1]:.0f}] -> Expected: {expected} | "
            f"Predicted: {predicted} (Prob Class 0: {prob_0:.4f}, Class 1: {prob_1:.4f})"
        )

    print("-" * 65)
    print(f" Initial Loss   : {initial_loss:.6f}")
    print(f" Final Loss     : {loss:.6f}")
    print(f" Final Accuracy : {accuracy:.1f}%")
    print("=" * 65)


def run_attention_demo() -> None:
    """Runs a human-readable Scaled Dot-Product Self-Attention matrix demonstration."""
    print("\n" + "=" * 65)
    print(" NYSI Phase 3.3: Scaled Dot-Product Self-Attention Demonstration")
    print("=" * 65)

    tokens = ["Hello", "NYSI", "is", "cool"]
    d_model = 8

    attention = ScaledDotProductAttention(d_model=d_model, seed=42, causal=True)
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(len(tokens), d_model))

    output, attn_weights = attention.forward(X, return_attention=True)

    print("\nFormatted Single-Head Attention Matrix (Causal Masking Enabled):")
    print(f"{'':10s}", end="")
    for t in tokens:
        print(f"{t:>10s}", end="")
    print()

    for i, tok_query in enumerate(tokens):
        print(f"{tok_query:10s}", end="")
        for j in range(len(tokens)):
            weight = attn_weights[i, j]
            print(f"{weight:10.4f}", end="")
        print()

    print("\nPipeline Verification:")
    print(f"  Input Tokens       : {tokens}")
    print(f"  Input Representation X Shape : {X.shape}")
    print(f"  Attention Output Shape       : {output.shape}")
    print(f"  Attention Weights Matrix     : {attn_weights.shape}")

    row_sums = np.sum(attn_weights, axis=-1)
    print(f"  Row Sums (Should be 1.0)     : {np.round(row_sums, 4)}")
    print("=" * 65)


def run_multi_head_attention_demo() -> None:
    """Runs a human-readable Multi-Head Self-Attention matrix demonstration for each head."""
    print("\n" + "=" * 65)
    print(" NYSI Phase 3.4: Multi-Head Self-Attention Demonstration")
    print("=" * 65)

    tokens = ["Hello", "NYSI", "is", "cool"]
    d_model = 8
    num_heads = 2
    d_head = d_model // num_heads

    mha = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads, causal=True, seed=42)
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(len(tokens), d_model))

    output, attn_weights = mha.forward(X, return_attention=True)

    print(f"Configuration: d_model={d_model}, num_heads={num_heads}, d_head={d_head}, causal=True\n")

    for h in range(num_heads):
        print(f"--- HEAD {h + 1} Attention Matrix ---")
        print(f"{'':10s}", end="")
        for t in tokens:
            print(f"{t:>10s}", end="")
        print()

        for i, tok_query in enumerate(tokens):
            print(f"{tok_query:10s}", end="")
            for j in range(len(tokens)):
                weight = attn_weights[h, i, j]
                print(f"{weight:10.4f}", end="")
            print()
        print()

    print("Multi-Head Verification Metrics:")
    print(f"  Input Tokens Representation X Shape : {X.shape}")
    print(f"  Per-Head Dimensions (d_head)        : {d_head}")
    print(f"  Multi-Head Attention Weights Shape  : {attn_weights.shape} (num_heads, N, N)")
    print(f"  Final Output Representation Shape   : {output.shape}")

    row_sums_h1 = np.sum(attn_weights[0], axis=-1)
    row_sums_h2 = np.sum(attn_weights[1], axis=-1)
    print(f"  Head 1 Row Sums (Should be 1.0)     : {np.round(row_sums_h1, 4)}")
    print(f"  Head 2 Row Sums (Should be 1.0)     : {np.round(row_sums_h2, 4)}")
    print("=" * 65)


def run_layernorm_demo() -> None:
    """Runs a human-readable Layer Normalization (LayerNorm) demonstration."""
    print("\n" + "=" * 65)
    print(" NYSI Phase 3.5: Layer Normalization Demonstration")
    print("=" * 65)

    d_model = 8
    ln = LayerNorm(normalized_shape=d_model)
    rng = np.random.default_rng(42)

    X = rng.normal(loc=10.0, scale=5.0, size=(4, d_model))
    Y_target = rng.normal(loc=0.0, scale=1.0, size=(4, d_model))
    output = ln.forward(X)

    mean_before = np.mean(X, axis=-1)
    mean_after = np.mean(output, axis=-1)
    var_after = np.var(output, axis=-1)

    loss_fn = MSELoss()
    passed_grad_check, errors = check_gradient(ln, loss_fn, X, Y_target, eps=1e-7)

    print(f"Input Shape          : {X.shape}")
    print(f"Output Shape         : {output.shape}")
    print(f"Mean Before Norm     : {np.round(mean_before, 4)}")
    print(f"Mean After Norm      : {np.round(mean_after, 6)} (Should be ~0.0)")
    print(f"Variance After Norm  : {np.round(var_after, 6)} (Should be ~1.0)")
    print("-" * 65)
    print("Gradient Check Verification (Finite Difference vs Analytical):")
    print(f"  Passed             : {passed_grad_check}")
    print(f"  Max Relative Error : {max(errors):.2e}")
    print("=" * 65)


def run_feed_forward_demo() -> None:
    """Runs a human-readable Position-wise Feed-Forward Network demonstration."""
    print("\n" + "=" * 65)
    print(" NYSI Phase 3.6: Position-wise Feed-Forward Network Demonstration")
    print("=" * 65)

    d_model = 16
    d_ff = 64
    ffn = FeedForwardNetwork(d_model=d_model, d_ff=d_ff, seed=44)
    rng = np.random.default_rng(42)

    X = rng.normal(0.0, 1.0, size=(4, d_model))
    Y_target = rng.normal(0.0, 1.0, size=(4, d_model))
    output = ffn.forward(X)

    gelu = GELU()
    large_inputs = np.array([-1000.0, -100.0, -50.0, 0.0, 50.0, 100.0, 1000.0])
    large_outputs = gelu.forward(large_inputs)
    stable_flag = not (np.isnan(large_outputs).any() or np.isinf(large_outputs).any())

    loss_fn = MSELoss()
    passed_grad_check, errors = check_gradient(ffn, loss_fn, X, Y_target, eps=1e-7)

    print(f"Configuration        : d_model={d_model}, d_ff={d_ff}")
    print(f"Input Shape          : {X.shape}")
    print(f"Output Shape         : {output.shape}")
    print(f"GELU Numerical Stability Check : Stable={stable_flag}")
    print("-" * 65)
    print("Gradient Check Verification (Finite Difference vs Analytical):")
    print(f"  Passed             : {passed_grad_check}")
    print(f"  Max Relative Error : {max(errors):.2e}")
    print("=" * 65)


def run_transformer_block_demo() -> None:
    """Runs a human-readable Pre-LayerNorm Transformer Block demonstration."""
    print("\n" + "=" * 65)
    print(" NYSI Phase 3.7: Pre-LayerNorm Transformer Block Demonstration")
    print("=" * 65)

    d_model = 16
    num_heads = 4
    d_ff = 64
    causal = True

    block = TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        causal=causal,
        seed=43,
    )

    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(4, d_model))
    Y_target = rng.normal(0.0, 1.0, size=(4, d_model))

    output = block.forward(X)

    block_zero = TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, seed=43)
    block_zero.attention.o_proj.weights.data.fill(0.0)
    block_zero.attention.o_proj.bias.data.fill(0.0)
    block_zero.ffn.linear2.weights.data.fill(0.0)
    block_zero.ffn.linear2.bias.data.fill(0.0)

    zero_sublayer_out = block_zero.forward(X)
    res_identity_pass = np.allclose(zero_sublayer_out, X)

    has_nan = np.isnan(output).any()
    has_inf = np.isinf(output).any()

    loss_fn = MSELoss()
    passed_grad_check, errors = check_gradient(block, loss_fn, X, Y_target, eps=1e-7)

    print("Configuration:")
    print(f"  d_model   : {d_model}")
    print(f"  num_heads : {num_heads}")
    print(f"  d_head    : {d_model // num_heads}")
    print(f"  d_ff      : {d_ff}")
    print(f"  causal    : {causal}")

    print("\nTensor Shapes:")
    print(f"  Input Shape          : {X.shape}")
    print(f"  Final Output Shape   : {output.shape}")

    print("\nResidual Verification:")
    print(f"  Attention & FFN Residual Identity Test : {'PASS' if res_identity_pass else 'FAIL'}")

    print("\nNumerical Stability:")
    print(f"  NaN Detected         : {has_nan}")
    print(f"  Inf Detected         : {has_inf}")

    print("\nGradient Verification (Finite Difference vs Analytical):")
    print(f"  Passed               : {passed_grad_check}")
    print(f"  Max Relative Error   : {max(errors):.2e}")
    print("=" * 65)


def run_language_model_demo() -> None:
    """Runs a human-readable Transformer Language Model demonstration."""
    print("\n" + "=" * 65)
    print(" NYSI Phase 3.8: Transformer Stack & Language Model Demonstration")
    print("=" * 65)

    tokenizer = BPETokenizer(vocab_size=300)
    tokenizer.train("Hello NYSI deep learning transformer language model architecture!")

    text = "Hello NYSI"
    token_ids = np.array(tokenizer.encode(text, add_special_tokens=False), dtype=int)

    vocab_size = len(tokenizer.vocab)
    d_model = 16
    num_heads = 4
    num_layers = 2
    d_ff = 64
    max_len = 128
    causal = True

    model = TransformerLanguageModel(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        max_len=max_len,
        causal=causal,
        seed=42,
    )

    logits = model.forward(token_ids)
    param_count = model.parameter_count()

    has_nan = np.isnan(logits).any()
    has_inf = np.isinf(logits).any()

    # Gradient verification on small model
    small_model = TransformerLanguageModel(
        vocab_size=17,
        d_model=8,
        num_heads=2,
        num_layers=2,
        d_ff=16,
        max_len=16,
        causal=True,
        seed=43,
    )
    rng = np.random.default_rng(42)
    small_tokens = np.array([1, 4, 8, 12], dtype=int)
    Y_logits_target = rng.normal(0.0, 1.0, size=(4, 17))
    loss_fn = MSELoss()

    passed_grad_check, errors = check_gradient(small_model.lm_head, loss_fn, small_model.stack.forward(small_model.positional.forward(small_model.embedding.forward(small_tokens))), Y_logits_target, eps=1e-7)

    print("Configuration:")
    print(f"  vocab_size : {vocab_size}")
    print(f"  d_model    : {d_model}")
    print(f"  num_heads  : {num_heads}")
    print(f"  num_layers : {num_layers}")
    print(f"  d_ff       : {d_ff}")
    print(f"  max_len    : {max_len}")
    print(f"  causal     : {causal}")

    print("\nArchitecture:")
    print("  Token IDs -> Embedding -> Sinusoidal Positional Encoding -> Transformer Stack (2 Blocks + Final LN) -> Language Model Head -> Logits")

    print(f"\nExample Input Text: '{text}'")
    print("\nTensor Shapes:")
    print(f"  Token IDs Shape       : {token_ids.shape}")
    print(f"  Vocabulary Logits     : {logits.shape} (sequence_length, vocab_size)")

    print(f"\nParameter Count:")
    print(f"  Total Scalar Parameters : {param_count}")

    print("\nNumerical Stability:")
    print(f"  NaN Detected          : {has_nan}")
    print(f"  Inf Detected          : {has_inf}")

    print("\nGradient Verification (Finite Difference vs Analytical):")
    print(f"  Passed                : {passed_grad_check}")
    print(f"  Max Relative Error    : {max(errors):.2e}")
    print("=" * 65)


if __name__ == "__main__":
    run_xor_demo()
    run_attention_demo()
    run_multi_head_attention_demo()
    run_layernorm_demo()
    run_feed_forward_demo()
    run_transformer_block_demo()
    run_language_model_demo()
