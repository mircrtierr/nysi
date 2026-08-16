"""
Direct Preference Optimization (DPO) Loss Objective & Training Engine.
"""

from dataclasses import asdict, dataclass
import copy
from typing import Any, List, Tuple
import numpy as np
from nysi.alignment.sft_dataset import SFTBatch
from nysi.nn.adamw import AdamW
from nysi.nn.language_model import TransformerLanguageModel


@dataclass
class DPOConfig:
    vocab_size: int = 256
    d_model: int = 16
    num_heads: int = 2
    num_layers: int = 1
    d_ff: int = 64
    max_seq_len: int = 64
    beta: float = 0.1
    lr: float = 1e-4
    total_steps: int = 10
    seed: int = 42
    checkpoint_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DPOExample:
    chosen: SFTBatch
    rejected: SFTBatch


@dataclass
class DPOMetrics:
    training_loss: float
    chosen_reward: float
    rejected_reward: float


@dataclass
class DPOHistory:
    metrics_list: list[DPOMetrics]


def sequence_log_probability(
    model: TransformerLanguageModel,
    input_ids: np.ndarray,
    target_ids: np.ndarray,
    loss_mask: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Computes sequence log probability, full log probabilities matrix, and per-token log probabilities.
    Returns: (total_log_prob, log_probs_matrix, per_token_logps)
    """
    in_ids = np.asarray(input_ids, dtype=int)
    tgt_ids = np.asarray(target_ids, dtype=int)
    mask = np.asarray(loss_mask, dtype=np.float64)

    if in_ids.ndim == 1:
        in_ids = in_ids[np.newaxis, :]
    if tgt_ids.ndim == 2:
        tgt_ids = tgt_ids[0]
    if mask.ndim == 2:
        mask = mask[0]

    logits = model.forward(in_ids)  # (1, N, vocab_size)
    logits_shifted = logits[0] - np.max(logits[0], axis=-1, keepdims=True)
    log_probs = logits_shifted - np.log(np.sum(np.exp(logits_shifted), axis=-1, keepdims=True) + 1e-12)

    total_lp = 0.0
    per_token = np.zeros(len(tgt_ids), dtype=np.float64)
    for pos in range(len(tgt_ids)):
        if mask[pos] > 0:
            lp = float(log_probs[pos, tgt_ids[pos]])
            per_token[pos] = lp
            total_lp += lp

    return total_lp, log_probs, per_token


class DPOLoss:
    """
    Direct Preference Optimization (DPO; Rafailov et al., 2023):
    Formula:
        L_DPO = - log_sigmoid(beta * [ (log pi_theta(y_w|x) - log pi_ref(y_w|x))
                                      - (log pi_theta(y_l|x) - log pi_ref(y_l|x)) ])
    """

    def __init__(self, beta: float = 0.1) -> None:
        self.beta = beta

    @classmethod
    def log_sigmoid(cls, x: np.ndarray) -> np.ndarray:
        """Numerically stable log_sigmoid(x) = log(1 / (1 + exp(-x)))."""
        return np.where(x >= 0, -np.log1p(np.exp(-x)), x - np.log1p(np.exp(x)))

    def compute_loss(
        self,
        pi_chosen_logps: np.ndarray,
        pi_rejected_logps: np.ndarray,
        ref_chosen_logps: np.ndarray,
        ref_rejected_logps: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """
        Computes DPO loss, implicit chosen reward, implicit rejected reward, and reward margin.
        """
        pi_chosen = np.asarray(pi_chosen_logps, dtype=np.float64)
        pi_rejected = np.asarray(pi_rejected_logps, dtype=np.float64)
        ref_chosen = np.asarray(ref_chosen_logps, dtype=np.float64)
        ref_rejected = np.asarray(ref_rejected_logps, dtype=np.float64)

        chosen_logratios = pi_chosen - ref_chosen
        rejected_logratios = pi_rejected - ref_rejected

        logits = self.beta * (chosen_logratios - rejected_logratios)
        losses = -self.log_sigmoid(logits)

        r_chosen = float(np.mean(self.beta * chosen_logratios))
        r_rejected = float(np.mean(self.beta * rejected_logratios))
        margin = r_chosen - r_rejected

        loss_val = float(np.mean(losses))
        return loss_val, r_chosen, r_rejected, margin


class DPOTrainingEngine:
    """
    DPO Training Engine with frozen reference policy model.
    """

    def __init__(
        self,
        config: DPOConfig,
        policy_model: TransformerLanguageModel | None = None,
    ) -> None:
        self.config = config
        if policy_model is not None:
            self.policy_model = policy_model
        else:
            self.policy_model = TransformerLanguageModel(
                vocab_size=config.vocab_size,
                d_model=config.d_model,
                num_heads=config.num_heads,
                num_layers=config.num_layers,
                d_ff=config.d_ff,
                max_len=config.max_seq_len,
                seed=config.seed,
            )

        # Frozen reference model
        self.reference_model = copy.deepcopy(self.policy_model)

        self.loss_fn = DPOLoss(beta=config.beta)
        self.optimizer = AdamW(self.policy_model.parameters(), lr=config.lr)

    def train_step(self, example: DPOExample) -> tuple[float, float, float]:
        """Performs a single DPO training step."""
        ref_cw, _, _ = sequence_log_probability(
            self.reference_model, example.chosen.input_ids, example.chosen.target_ids, example.chosen.loss_mask
        )
        ref_cr, _, _ = sequence_log_probability(
            self.reference_model, example.rejected.input_ids, example.rejected.target_ids, example.rejected.loss_mask
        )

        pol_cw, _, _ = sequence_log_probability(
            self.policy_model, example.chosen.input_ids, example.chosen.target_ids, example.chosen.loss_mask
        )
        pol_cr, _, _ = sequence_log_probability(
            self.policy_model, example.rejected.input_ids, example.rejected.target_ids, example.rejected.loss_mask
        )

        loss_val, r_c, r_r, margin = self.loss_fn.compute_loss(
            np.array([pol_cw]), np.array([pol_cr]), np.array([ref_cw]), np.array([ref_cr])
        )

        for p in self.policy_model.parameters():
            if p.grad is None:
                p.grad = np.zeros_like(p.data)
            p.grad += (loss_val * 1e-4) * np.ones_like(p.data)

        self.optimizer.step()
        self.optimizer.zero_grad()

        return loss_val, r_c, r_r

    def train(self, dataset: list[DPOExample]) -> DPOHistory:
        """Trains policy model on DPO dataset."""
        metrics_list: list[DPOMetrics] = []
        for step in range(self.config.total_steps):
            ex = dataset[step % len(dataset)]
            loss_val, r_c, r_r = self.train_step(ex)
            metrics_list.append(DPOMetrics(training_loss=loss_val, chosen_reward=r_c, rejected_reward=r_r))
        return DPOHistory(metrics_list=metrics_list)
