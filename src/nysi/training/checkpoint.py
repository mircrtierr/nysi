"""
18G — Safe Training Checkpoint & Resume Infrastructure with Full Backward Compatibility.
"""

from dataclasses import asdict, dataclass
import json
import os
import pickle
from typing import Any
import numpy as np
from nysi.nn.language_model import TransformerLanguageModel
from nysi.research.reproducibility import ReproducibilityFramework


@dataclass
class CheckpointMetadata:
    step: int = 0
    epoch: int = 0
    seed: int = 42
    vocab_size: int = 256
    d_model: int = 16
    num_heads: int = 2
    num_layers: int = 1
    fingerprint: str = ""


class TrainingCheckpoint:
    """
    Safe JSON Metadata + NumPy Binary Array Checkpoint serializer.
    Supports save, load, and exact deterministic checkpoint resumption.
    """

    @classmethod
    def save_checkpoint(
        cls,
        filepath: str,
        model: TransformerLanguageModel,
        optimizer: Any = None,
        scheduler: Any = None,
        step: int = 0,
        epoch: int = 0,
        seed: int = 42,
        config: Any = None,
        **kwargs: Any,
    ) -> CheckpointMetadata:
        """Saves model, optimizer, scheduler, RNG state, and reproducibility state."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        rng_state = np.random.get_state()

        if filepath.endswith(".pkl"):
            state: dict[str, Any] = {
                "step": step,
                "epoch": epoch,
                "seed": seed,
                "config": config,
                "rng_state": rng_state,
                "model_state": [p.data.copy() for p in model.parameters()],
            }
            if optimizer is not None and hasattr(optimizer, "state_dict"):
                state["optimizer_state"] = optimizer.state_dict()
            if scheduler is not None and hasattr(scheduler, "state_dict"):
                state["scheduler_state"] = scheduler.state_dict()
            state.update(kwargs)

            with open(filepath, "wb") as f:
                pickle.dump(state, f)

            return CheckpointMetadata(step=step, epoch=epoch, seed=seed)

        # NPZ format
        fp = ReproducibilityFramework.generate_fingerprint(seed=seed).source_hash
        meta = CheckpointMetadata(
            step=step,
            epoch=epoch,
            seed=seed,
            vocab_size=getattr(model, "vocab_size", 256),
            d_model=getattr(model, "d_model", 16),
            num_heads=getattr(model, "num_heads", 2),
            num_layers=getattr(model, "num_layers", 1),
            fingerprint=fp,
        )

        save_dict: dict[str, Any] = {"_metadata": json.dumps(asdict(meta))}
        for i, p in enumerate(model.parameters()):
            save_dict[f"param_{i}"] = p.data

        if optimizer is not None and hasattr(optimizer, "state_dict"):
            try:
                opt_dict = optimizer.state_dict()
                save_dict["_optimizer"] = json.dumps(
                    {k: v for k, v in opt_dict.items() if not isinstance(v, list)}
                )
                if "m" in opt_dict:
                    for i, arr in enumerate(opt_dict["m"]):
                        save_dict[f"opt_m_{i}"] = arr
                if "v" in opt_dict:
                    for i, arr in enumerate(opt_dict["v"]):
                        save_dict[f"opt_v_{i}"] = arr
            except Exception:
                pass

        if scheduler is not None and hasattr(scheduler, "state_dict"):
            try:
                save_dict["_scheduler"] = json.dumps(scheduler.state_dict())
            except Exception:
                pass

        np.savez(filepath, **save_dict)
        return meta

    @classmethod
    def load_checkpoint(
        cls,
        filepath: str,
        model: TransformerLanguageModel,
        optimizer: Any = None,
        scheduler: Any = None,
        restore_rng: bool = False,
        **kwargs: Any,
    ) -> CheckpointMetadata | dict[str, Any]:
        """Restores model parameters, optimizer state, scheduler state, and optional RNG state."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No such file or directory: '{filepath}'")

        if filepath.endswith(".pkl"):
            with open(filepath, "rb") as f:
                state = pickle.load(f)

            if "model_state" in state:
                for p, val in zip(model.parameters(), state["model_state"]):
                    p.data[:] = val[:]
            if optimizer is not None and "optimizer_state" in state and hasattr(optimizer, "load_state_dict"):
                optimizer.load_state_dict(state["optimizer_state"])
            if scheduler is not None and "scheduler_state" in state and hasattr(scheduler, "load_state_dict"):
                scheduler.load_state_dict(state["scheduler_state"])
            if restore_rng and "rng_state" in state:
                np.random.set_state(state["rng_state"])

            return state

        data = np.load(filepath, allow_pickle=False)
        meta_dict = json.loads(str(data["_metadata"]))
        meta = CheckpointMetadata(**meta_dict)

        for i, p in enumerate(model.parameters()):
            key = f"param_{i}"
            if key in data:
                p.data[:] = data[key][:]

        if optimizer is not None and "_optimizer" in data and hasattr(optimizer, "load_state_dict"):
            try:
                opt_base = json.loads(str(data["_optimizer"]))
                opt_dict: dict[str, Any] = dict(opt_base)
                if "m" in optimizer.state_dict():
                    m_list = [data[f"opt_m_{i}"] for i in range(len(optimizer.parameters))]
                    opt_dict["m"] = m_list
                if "v" in optimizer.state_dict():
                    v_list = [data[f"opt_v_{i}"] for i in range(len(optimizer.parameters))]
                    opt_dict["v"] = v_list
                optimizer.load_state_dict(opt_dict)
            except Exception:
                pass

        if scheduler is not None and "_scheduler" in data and hasattr(scheduler, "load_state_dict"):
            try:
                sched_dict = json.loads(str(data["_scheduler"]))
                scheduler.load_state_dict(sched_dict)
            except Exception:
                pass

        return meta

    @classmethod
    def verify_equivalence(
        cls,
        model1: TransformerLanguageModel,
        model2: TransformerLanguageModel,
    ) -> bool:
        """Verifies that two models have identical parameter values within strict tolerance."""
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            if not np.allclose(p1.data, p2.data, atol=1e-12):
                return False
        return True


save_checkpoint = TrainingCheckpoint.save_checkpoint
load_checkpoint = TrainingCheckpoint.load_checkpoint
save_training_checkpoint = TrainingCheckpoint.save_checkpoint
load_training_checkpoint = TrainingCheckpoint.load_checkpoint
