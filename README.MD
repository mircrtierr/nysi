# NYSI

**NYSI** is an experimental AI system built progressively from the ground up for educational and research purposes.

The objective of NYSI is to construct a transparent, fully understood language model and AI system layer by layer — starting from raw text processing and tensor mathematics up to an autonomous coding intelligence engine, pretraining pipeline, research-grade training infrastructure, alignment subsystem, production inference runtime, local intelligent AI runtime, dense semantic vector embeddings, multi-agent orchestration engine, speculative decoding, distributed parallel agent execution, architectural audit benchmarks, FlashAttention online softmax, Sparse Mixture-of-Experts (MoE), Paged KV Cache memory paging, advanced training stability, Selective State Space Models (Mamba/RWKV), INT8/INT4 Quantized MoE expert packing, Hybrid Transformer-SSM iterative RLAIF self-improvement, and empirical model training & capability validation.

> **Scientific Integrity Statement**: NYSI is designed as an educational, first-principles research framework to understand the internal mechanics of Transformer architectures, state space models, vector embeddings, multi-agent team orchestration, and speculative sampling. While the underlying mathematics, backpropagation, state machines, and data pipelines are engineered with strict mechanical correctness and test coverage, small-scale models trained on CPU corpora do NOT possess human-level intelligence or ChatGPT-equivalent capabilities. Engineering correctness is clearly distinguished from model capability.

---

## 🗺️ Long-Term Development Roadmap

NYSI is being developed incrementally across 21 core architectural phases:

1. **Tokenizer** *(Completed)*: Custom Byte-Level BPE subword text tokenization engine built from scratch.
2. **Neural Network Fundamentals** *(Completed)*: Core tensor operations, layer abstractions, manual backpropagation, and optimizer from scratch.
3. **Transformer Language Model** *(Completed)*: Token embeddings, positional encodings, scaled dot-product self-attention, multi-head attention, LayerNorm, position-wise GELU FFN, Pre-LN blocks, and vocabulary projection head.
4. **Training Pipeline** *(Completed)*: AdamW optimizer, decoupled weight decay, Warmup + Cosine Decay scheduler, causal LM dataset loader, global gradient clipping, validation evaluation, and checkpoint save/load.
5. **Custom Inference Engine** *(Completed)*: Autoregressive text generation, greedy decoding, temperature sampling, top-k, top-p/nucleus sampling, repetition penalty, per-layer KV-caching, and cached vs uncached equivalence.
6. **Codebase Intelligence & Context Processing** *(Completed)*: Recursive repository scanning, AST symbol extraction, structure-aware chunking, hybrid TF-IDF vector matrix computation, and context windowing.
7. **Autonomous Coding Agent** *(Completed)*: Explicit state machine, path sandboxing, tool execution engine, structured planner, unified diff patch engine, test verification & stack trace failure analysis, and autonomous self-correction loop.
8. **Pretraining & Model Scaling** *(Completed)*: Corpus cleaner, sharded token dataset, dataset persistence, training metrics, numerical perplexity evaluation, deterministic checkpoint resumption, optional weight tying, and scaling benchmark.
9. **Large-Scale Data & Model Training Infrastructure** *(Completed)*: Streaming corpus reader, dataset manifests, SHA-256 deduplication, quality filtering, token packing, weighted dataset sampling, micro-batch gradient accumulation, and FLOPs estimator.
10. **Instruction Tuning & Alignment** *(Completed)*: Instruction/response dataset representation, formatting, special alignment tokens (`<SYSTEM>`, `<USER>`, `<ASSISTANT>`), response-only loss masking, `MaskedCrossEntropyLoss`, SFT training engine, preference dataset, DPO engine with frozen reference model, analytical DPO loss & gradient computation, and alignment evaluation.
11. **Production Inference, Chat & Model Serving** *(Completed)*: Production autoregressive text generator, KV-cache abstraction, context window management, conversational chat engine, interactive CLI, model inspection, safe loader, and objective generation quality metrics.
12. **Intelligent Runtime, RAG, Tool-Augmented AI & Production Serving** *(Completed)*: INT8/INT4 symmetric quantization, Lexical TF-IDF document chunking and vector retrieval, secure tool/function calling, structured JSON output parser, persistent local memory, zero-dependency HTTP REST & SSE streaming server, and native SIMD kernels with NumPy fallback.
13. **Semantic Intelligence, Agent Orchestration & Speculative Decoding** *(Completed)*: Dense semantic embedding system, sequence pooling, vector index, Hybrid RAG, Multi-Agent Orchestration Engine, speculative decoding, and extended REST API endpoints.
14. **Distributed Runtime, Long-Context Intelligence & Parallel Agent Graphs** *(Completed)*: Zero-dependency TCP process message bus, pure NumPy collective communication operators, 1D Megatron-LM style Tensor Parallelism, Pipeline Parallelism, dynamic context compression, tiered hierarchical memory, and parallel agent task graph runner.
15. **Architecture Validation, Experimental Model Improvement & Research Benchmarking** *(Completed)*: Architecture auditor, Transformer correctness verifier, RoPE, RMSNorm, SwiGLU FFN, controlled ablation matrix, and reproducibility framework.
16. **Efficient Attention & Reasoning Research Infrastructure** *(Completed)*: Grouped-Query Attention (GQA), Multi-Query Attention (MQA), Generalized KV Cache, FlashAttention-style blockwise online softmax attention, Native C++ accelerated attention engine, synthetic reasoning generator, data quality filter, and reasoning evaluator.
17. **Sparse MoE, Paged KV Cache & Alignment Research Infrastructure** *(Completed)*: Sparse Mixture-of-Experts (`MoEConfig`, `Expert`, `TopKRouter`, `SparseMoELayer`), load balancing loss, Paged KV Cache (`KVPagePool`, `BlockTable`, `PagedKVCache`), Copy-On-Write prefix sharing (`fork()`, `release()`), Reward Model, Preference Dataset, DPO, PPO, and GAE.
18. **Advanced Training, Sparse Scaling & Alignment Research** *(Completed)*: MoE Training & Router Z-Loss ($\mathcal{L}_z$), `ExpertCapacityManager`, `MoEDiagnostics`, `AdamW`, `LionRef`, `CosineWithWarmup`, `TrainingStabilityMonitor`, global gradient clipping, `TrainingCheckpoint` exact equivalence verification, `CurriculumScheduler`, `PrecisionEvaluator`, `ModelScalingFramework`, `AlignmentEvaluatorExtended`, `ExperimentRegistry`, `StatisticalAnalyzer`, and 405 passing unit tests.
19. **Selective SSM, Quantized MoE & RLAIF Infrastructure** *(Completed)*: Discrete SSM ($x_t = \bar{A} x_{t-1} + \bar{B} u_t$), Mamba-inspired `SelectiveStateSpace`, educational $O(N)$ linear-time `RWKVInspiredRecurrence`, `SSMCorrectnessVerifier`, `SSMAttentionBenchmark`, Symmetric INT8/INT4 quantization (`SymmetricQuantizer`, `QuantizedTensor`), `QuantizedMoE`, `AIFeedbackGenerator`, `RLAIFPreferenceGenerator`, `RLAIFQualityFilter`, `RLAIFBenchmark`, and 413 passing unit tests.
20. **Hybrid Transformer–SSM, Quantized MoE & Iterative RLAIF Research Infrastructure** *(Completed)*: `HybridConfig`, `MergeGate` (`residual`, `weighted`, `learned_gate`), `HybridBlock`, `HybridStack`, `HybridCorrectnessVerifier`, `HybridBenchmark`, `ExpertPacker`, `HybridMoE`, `HybridMoEMemoryAnalyzer`, `SelfPlayGenerator`, `FeedbackCyclePipeline`, `SelfImprovementManager`, `RLAIFIterationBenchmark`, and 422 passing unit tests.
21. **Actual Model Training & Capability Validation** *(Completed)*:
    - **21A & 21B Dataset Pipeline & Pretraining**: `DatasetPipeline` (Ingestion $\to$ Clean $\to$ SHA-256 Dedup $\to$ Quality Filter $\to$ Tokenize Split) and `PretrainingLoop` (Autoregressive cross-entropy loss, backprop, AdamW update, gradient norm clipping).
    - **21C & 21D Gradient Verification & Overfitting Harness**: `GradientChecker` (Analytical vs Central Finite-Difference numerical gradients $g_{\text{numerical}} = \frac{\mathcal{L}(W+\epsilon) - \mathcal{L}(W-\epsilon)}{2\epsilon}$) and `OverfittingTestHarness` (Loss reduction to $0.0000$ / $100\%$ reduction).
    - **21E & 21F Real LM Benchmark & Experiments A-D**: `LanguageModelingBenchmark` (Transformer vs SSM vs Hybrid vs Hybrid-MoE) and `Phase21Experiments` (Experiments A, B, C, and D), CLI suite (`python -m nysi.phase21 demo`), and **428 / 428 passing unit tests**.

---

## ⚡ Phase 21 Architecture & Subsystems

```
                       NYSI PHASE 21
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
     Dataset Pipeline    Pretraining       Gradient Checker
     Raw -> Clean ->     Loop (Loss &      Analytical vs
     Dedup -> Split      AdamW Update)     Finite-Difference
          │                 │                 │
     Overfitting Test    Real LM           Experimental
     Harness (0.0000     Benchmark         Matrix (A - D)
     Loss Verification)  (PPL & Tok/s)     
          │                 │                 │
          └─────────────────┼─────────────────┘
                            │
                            ▼
                 Master Research Benchmark
```

### Mathematical Formulations

- **Categorical Cross-Entropy Loss & Logit Gradients**:
  $$\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i=1}^N \log P_{i, y_i}, \quad \frac{\partial \mathcal{L}}{\partial z_i} = \frac{P_i - y_i}{N}$$
- **Central Finite-Difference Numerical Gradient**:
  $$g_{\text{numerical}} = \frac{\mathcal{L}(W + \epsilon) - \mathcal{L}(W - \epsilon)}{2\epsilon}, \quad \epsilon = 10^{-5}$$
- **Relative Error Metric**:
  $$\text{Relative Error} = \frac{\|g_{\text{analytical}} - g_{\text{numerical}}\|_2}{\|g_{\text{analytical}}\|_2 + \|g_{\text{numerical}}\|_2 + 10^{-12}}$$

### CLI Usage & Examples

```bash
# Run End-to-End Phase 21 Demonstration
python -m nysi.phase21 demo

# Run Overfitting Test Harness
python -m nysi.phase21 overfit

# Run Analytical vs Finite-Difference Gradient Checker
python -m nysi.phase21 gradient-check

# Run Experimental Matrix A-D
python -m nysi.phase21 experiments

# Execute Phase 21 Master Research Benchmark
python -m nysi.phase21 benchmark
```

---

## 🧠 Phase 0 — 21 Foundations

### Running Complete Regression Suite

```bash
# Run complete regression test suite across all 21 phases (428 tests passing)
$env:PYTHONPATH="src"; python -m unittest discover -s tests
```

---

## 📜 License

MIT License. Built for open research and educational exploration.
