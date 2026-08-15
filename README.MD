# NYSI

**NYSI** is an experimental AI system built progressively from the ground up for educational and research purposes.

The objective of NYSI is to construct a transparent, fully understood language model and AI system layer by layer — starting from raw text processing and tensor mathematics up to an autonomous coding intelligence engine.

---

## 🗺️ Long-Term Development Roadmap

NYSI is being developed incrementally across 7 core architectural phases:

1. **Tokenizer** *(Completed)*: Custom Byte-Level BPE subword text tokenization engine built from scratch.
2. **Neural Network Fundamentals** *(Completed)*: Core tensor operations, layer abstractions, manual backpropagation, and optimizer from scratch.
3. **Transformer Language Model** *(Completed Phase 3)*:
   - **3.1 Token Embeddings** *(Completed)*: Continuous dense vector embedding lookup table.
   - **3.2 Positional Encodings** *(Completed)*: Sinusoidal and learned positional encoding layers.
   - **3.3 Scaled Dot-Product Self-Attention** *(Completed)*: Single-head self-attention with Q/K/V projections and causal masking.
   - **3.4 Multi-Head Self-Attention** *(Completed)*: Multi-head attention mechanism with linear projections, head splitting & concatenation, and output projection.
   - **3.5 Layer Normalization** *(Completed)*: Token-wise LayerNorm with learnable scale ($\gamma$) and shift ($\beta$) parameters and closed-form manual backpropagation.
   - **3.6 Position-wise Feed-Forward Network** *(Completed)*: $\text{Linear}_1 \to \text{GELU} \to \text{Linear}_2$ expansion network with $4 \times d_{\text{model}}$ hidden dimension.
   - **3.7 Pre-LayerNorm Transformer Block** *(Completed)*: Unified Transformer block composing LayerNorm, Multi-Head Attention, and FFN with dual residual connections.
   - **3.8 Transformer Stack & Language Model Head** *(Completed)*: Full Transformer language model composing $L$ blocks, Final LayerNorm, and Vocabulary Projection Head ($X \to \text{Logits} \in \mathbb{R}^{B \times N \times V}$).
4. **Training Pipeline** *(Next Phase)*: Loss functions, CrossEntropyLoss next-token targets, learning rate schedulers, Adam/AdamW optimizers, distributed data loading, and training loop orchestration.
5. **Custom Inference Engine**: KV-caching, sampling algorithms (top-k, top-p, temperature), and optimized generation loops.
6. **Codebase Intelligence**: AST parsing, repository indexing, and context retrieval.
7. **Autonomous Coding Agent**: Tool execution, reasoning loop, and self-correcting agentic workflows.

---

## 🧠 Phase 3.8 — Transformer Stack & Language Model Head

### Architectural Flow
```
                Token IDs [B, N]
                       │
                       ▼
             Token Embedding [B, N, D]
                       │
                       ▼
      Sinusoidal Positional Encoding [B, N, D]
                       │
                       ▼
            Transformer Block 1 [B, N, D]
                       │
                       ▼
            Transformer Block 2 [B, N, D]
                       │
                       ▼
                     ...
                       │
                       ▼
            Transformer Block L [B, N, D]
                       │
                       ▼
             Final LayerNorm [B, N, D]
                       │
                       ▼
         Vocabulary Projection Head [B, N, V]
                       │
                       ▼
             Logits Tensor [B, N, V]
```

### Mathematical Formulation
For discrete integer token IDs $X_{\text{tokens}} \in \mathbb{Z}^{B \times N}$ and vocabulary size $V$, model dimension $D$, and $L$ blocks:

1. **Token Lookup**: $E = \text{Embedding}(X_{\text{tokens}}) \in \mathbb{R}^{B \times N \times D}$
2. **Positional Encoding**: $P = E + \text{PE} \in \mathbb{R}^{B \times N \times D}$
3. **Transformer Stack Forward Pass**:
   $$X_0 = P$$
   $$X_l = \text{TransformerBlock}_l(X_{l-1}) \quad (l = 1 \dots L)$$
   $$H = \text{FinalLayerNorm}(X_L) \in \mathbb{R}^{B \times N \times D}$$
4. **Language Model Head Projection**:
   $$\text{Logits} = H W_{\text{vocab}} + b_{\text{vocab}} \in \mathbb{R}^{B \times N \times V} \quad \text{where } W_{\text{vocab}} \in \mathbb{R}^{D \times V}, \; b_{\text{vocab}} \in \mathbb{R}^V$$

### Exact Parameter Count Formula
$$N_{\text{total}} = V \cdot D + L \cdot (12 D^2 + 13 D) + 2 D + (D \cdot V + V)$$

For $V = 300, D = 16, L = 2, d_{\text{ff}} = 64$:
$$N_{\text{total}} = 300(16) + 2[12(256) + 13(16)] + 2(16) + [16(300) + 300] = 16,492 \text{ scalar parameters}$$

### Complete Backpropagation Chain
$$\frac{\partial L}{\partial \text{Logits}} \xrightarrow{\text{LMHead}} \frac{\partial L}{\partial H} \xrightarrow{\text{FinalLN}} \frac{\partial L}{\partial X_L} \xrightarrow{\text{Block}_L \dots \text{Block}_1} \frac{\partial L}{\partial P} \xrightarrow{\text{PE (identity)}} \frac{\partial L}{\partial E} \xrightarrow{\text{Embedding}} \text{Accumulate } W_{\text{emb}}.\text{grad}$$

---

## 🧩 Phase 3.7 — Pre-LayerNorm Transformer Block

### Mathematical Formulation
$$X_1 = X + \text{MHA}(\text{LN}_1(X)), \quad Y = X_1 + \text{FFN}(\text{LN}_2(X_1))$$

---

## ⚡ Phase 3.6 — Position-wise Feed-Forward Network (FFN)

### Mathematical Formulation
$$\text{FFN}(X) = \text{GELU}(X W_1 + b_1) W_2 + b_2$$

---

## ⚖️ Phase 3.5 — Layer Normalization (LayerNorm)

### Mathematical Formulation
$$Y_i = \gamma \odot \left(\frac{X_i - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}\right) + \beta$$

---

## 🐙 Phase 3.4 — Multi-Head Self-Attention

### Mathematical Formulation
$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O + b_O$$

---

## ⚡ Phase 3.3 — Scaled Dot-Product Self-Attention

### Mathematical Formulation
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$

---

## 📍 Phase 3.2 — Positional Encodings

### Mathematical Formulation
$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / D}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / D}}\right)$$

---

## 💎 Phase 3.1 — Token Embeddings

### Mathematical Formulation
$$\mathbf{E} \in \mathbb{R}^{V \times D}, \quad Y[j] = \mathbf{E}[X[j]] \in \mathbb{R}^D$$

---

## 🧠 Phase 2 — Neural Network Fundamentals

### Running Demonstrations & Tests
```bash
# Run XOR, Attention, LayerNorm, FFN, Transformer Block, and Language Model demonstrations
python -m nysi.nn

# Run full test suite across all phases
python -m unittest discover -s tests
```

---

## 📜 License

MIT License. Built for open research and educational exploration.
