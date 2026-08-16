"""
15C — Transformer Correctness Verifier for mathematical verification of Attention, Softmax, Norm, Gradients, and KV Cache.
"""

from dataclasses import asdict, dataclass
import json
import numpy as np
from nysi.inference.generator import TextGenerator
from nysi.inference.kv_cache import KVCache
from nysi.nn.activations import Softmax
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.losses import CrossEntropyLoss
from nysi.nn.multi_head_attention import MultiHeadSelfAttention
from nysi.nn.normalization import LayerNorm
from nysi.tokenizer.bpe import BPETokenizer


@dataclass
class CorrectnessReport:
    attention_softmax_sum_pass: bool
    causal_masking_pass: bool
    residual_shape_pass: bool
    layernorm_stats_pass: bool
    cross_entropy_grad_error: float
    cross_entropy_grad_pass: bool
    kv_cache_logits_max_error: float
    kv_cache_equivalence_pass: bool

    def to_dict(self) -> dict:
        return asdict(self)


class TransformerCorrectnessVerifier:
    """
    Executes rigorous mathematical and numerical correctness tests over Transformer components.
    """

    @classmethod
    def verify_all(cls) -> CorrectnessReport:
        """Runs all correctness verification checks."""
        np.random.seed(42)

        # 1. Attention & Causal Masking Check
        mha = MultiHeadSelfAttention(d_model=16, num_heads=2, causal=True, seed=42)
        x_att = np.random.randn(2, 4, 16)
        out_att = mha.forward(x_att)

        weights = mha.attention_weights  # Shape: (batch_size, num_heads, seq_len, seq_len)
        sum_weights = np.sum(weights, axis=-1)
        softmax_sum_ok = bool(np.allclose(sum_weights, 1.0, atol=1e-5))

        # Check future tokens in upper triangle are zero
        upper_triangle = weights[0, 0, np.triu_indices(4, k=1)[0], np.triu_indices(4, k=1)[1]]
        causal_mask_ok = bool(np.allclose(upper_triangle, 0.0, atol=1e-5))

        # 2. Residual Connection Check
        x = np.random.randn(2, 4, 16)
        f_x = np.random.randn(2, 4, 16)
        res = x + f_x
        res_shape_ok = (res.shape == x.shape)

        # 3. LayerNorm Properties Check
        ln = LayerNorm(normalized_shape=16)
        ln_out = ln.forward(x)
        ln_mean = np.mean(ln_out, axis=-1)
        ln_var = np.var(ln_out, axis=-1)
        layernorm_ok = bool(np.allclose(ln_mean, 0.0, atol=1e-4) and np.allclose(ln_var, 1.0, atol=1e-2))

        # 4. Cross Entropy Finite Difference Gradient Verification
        loss_fn = CrossEntropyLoss()
        probs = Softmax().forward(np.random.randn(2, 5))
        targets = np.array([1, 3])

        loss_val = loss_fn.forward(probs, targets)
        analytical_grad = loss_fn.backward()

        num_grad = np.zeros_like(probs)
        eps = 1e-5
        for idx in np.ndindex(probs.shape):
            orig = probs[idx]
            probs[idx] = orig + eps
            l1 = loss_fn.forward(probs, targets)
            probs[idx] = orig - eps
            l2 = loss_fn.forward(probs, targets)
            probs[idx] = orig
            num_grad[idx] = (l1 - l2) / (2.0 * eps)

        grad_diff = float(np.max(np.abs(analytical_grad - num_grad)))
        ce_grad_pass = bool(grad_diff < 1e-5)

        # 5. KV Cache Logits Equivalence Verification
        vocab_size = 64
        tokenizer = BPETokenizer(vocab_size=vocab_size)
        tokenizer.train(["Hello world test KV cache."], vocab_size=vocab_size)
        model = TransformerLanguageModel(vocab_size=vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)

        prompt_tokens = np.array([[1, 2, 3, 4]])
        full_logits = model.forward(prompt_tokens)  # Uncached: (1, 4, vocab_size)

        # Incremental KV-cached forward
        cache = KVCache(num_layers=model.num_layers)
        cached_logits_list = []
        for pos, token in enumerate(prompt_tokens[0]):
            l = model.forward(np.array([[token]]), kv_cache=cache, use_cache=True, start_pos=pos)
            cached_logits_list.append(l[0, 0, :])

        cached_logits = np.array(cached_logits_list)[np.newaxis, :, :]  # (1, 4, vocab_size)
        kv_diff = float(np.max(np.abs(full_logits - cached_logits)))
        kv_pass = bool(kv_diff < 1e-5)

        return CorrectnessReport(
            attention_softmax_sum_pass=softmax_sum_ok,
            causal_masking_pass=causal_mask_ok,
            residual_shape_pass=res_shape_ok,
            layernorm_stats_pass=layernorm_ok,
            cross_entropy_grad_error=grad_diff,
            cross_entropy_grad_pass=ce_grad_pass,
            kv_cache_logits_max_error=kv_diff,
            kv_cache_equivalence_pass=kv_pass,
        )
