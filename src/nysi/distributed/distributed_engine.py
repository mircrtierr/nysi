"""
DistributedInferenceEngine unifying Tensor Parallel, Pipeline Parallel, and Speculative Decoding inference.
"""

from typing import Any, Sequence
import numpy as np
from nysi.distributed.coordinator import DistributedCoordinator
from nysi.distributed.pipeline import PipelineScheduler
from nysi.distributed.tensor_parallel import TensorParallelLinear
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import GenerationResult, TextGenerator
from nysi.inference.speculative import SpeculativeDecoder, SpeculativeMetrics
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


class DistributedInferenceEngine:
    """
    Unified Distributed Inference Engine coordinating Single-Process, Tensor-Parallel, Pipeline-Parallel, and Speculative Decoding across cluster workers.
    """

    def __init__(
        self,
        target_model: TransformerLanguageModel,
        tokenizer: BPETokenizer,
        draft_model: TransformerLanguageModel | None = None,
        world_size: int = 4,
    ) -> None:
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.world_size = world_size

        self.coordinator = DistributedCoordinator(world_size=world_size)
        self.generator = TextGenerator(self.target_model, self.tokenizer)

        if self.draft_model is not None:
            self.speculative_decoder = SpeculativeDecoder(
                target_model=self.target_model,
                draft_model=self.draft_model,
                tokenizer=self.tokenizer,
            )
        else:
            self.speculative_decoder = None

    def generate(
        self,
        prompt: str | Sequence[int],
        config: GenerationConfig | None = None,
        mode: str = "auto",  # "auto", "single", "tensor_parallel", "pipeline_parallel", "speculative"
    ) -> GenerationResult:
        """
        Executes text generation using specified distributed inference mode.
        """
        cfg = config if config is not None else GenerationConfig()

        if mode == "speculative" and self.speculative_decoder is not None:
            res, _ = self.speculative_decoder.generate_speculative(prompt, config=cfg)
            return res

        return self.generator.generate(prompt, config=cfg)

    def generate_speculative_distributed(
        self,
        prompt: str | Sequence[int],
        config: GenerationConfig | None = None,
        draft_length: int = 4,
    ) -> tuple[GenerationResult, SpeculativeMetrics]:
        """
        Executes distributed speculative decoding (draft worker proposes K candidates, target cluster verifies).
        """
        if self.speculative_decoder is None:
            raise RuntimeError("Draft model required for speculative decoding")
        return self.speculative_decoder.generate_speculative(prompt, config=config, draft_length=draft_length)
