"""
NYSI Neural Network Fundamentals Subsystem
Scratch-built neural network components using Python & NumPy.
"""

from nysi.nn.activations import GELU, ReLU, Sigmoid, Softmax, Tanh
from nysi.nn.adamw import AdamW
from nysi.nn.attention import ScaledDotProductAttention
from nysi.nn.embeddings import Embedding
from nysi.nn.feed_forward import FeedForwardNetwork, SwiGLUFeedForwardNetwork
from nysi.nn.grad_check import check_gradient, compute_numerical_gradient
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.layers import Layer, Linear
from nysi.nn.lm_head import LanguageModelHead
from nysi.nn.losses import CrossEntropyLoss, Loss, MSELoss
from nysi.nn.multi_head_attention import MultiHeadSelfAttention
from nysi.nn.normalization import LayerNorm, RMSNorm
from nysi.nn.optimizers import SGD
from nysi.nn.positional import (
    LearnedPositionalEncoding,
    RotaryPositionalEmbedding,
    SinusoidalPositionalEncoding,
)
from nysi.nn.schedulers import WarmupCosineScheduler
from nysi.nn.sequential import Sequential
from nysi.nn.tensor import Tensor
from nysi.nn.transformer import TransformerBlock
from nysi.nn.transformer_stack import TransformerStack

__all__ = [
    "Tensor",
    "Layer",
    "Linear",
    "Embedding",
    "SinusoidalPositionalEncoding",
    "LearnedPositionalEncoding",
    "RotaryPositionalEmbedding",
    "ScaledDotProductAttention",
    "MultiHeadSelfAttention",
    "LayerNorm",
    "RMSNorm",
    "FeedForwardNetwork",
    "SwiGLUFeedForwardNetwork",
    "TransformerBlock",
    "TransformerStack",
    "LanguageModelHead",
    "TransformerLanguageModel",
    "ReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "GELU",
    "Loss",
    "MSELoss",
    "CrossEntropyLoss",
    "SGD",
    "AdamW",
    "WarmupCosineScheduler",
    "Sequential",
    "check_gradient",
    "compute_numerical_gradient",
]
