"""Data, loss, metric, checkpoint, and serialization helpers for HBCL."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, TypedDict
import hashlib
import json
import random
import warnings

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.nn import functional as F
import numpy as np
import torch
import yaml


class BehaviorMode(str, Enum):
    """Scientific semantics available in the public implementation."""

    REPORTED_EXPERIMENT = "reported_experiment"
    PAPER_EQUATION = "paper_equation"


class CheckpointMigrationReport(TypedDict):
    loaded: list[str]
    renamed: list[str]
    ignored: list[str]
    missing: list[str]
    unexpected: list[str]


def set_random_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without changing backend policy."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def time_split(T: Any, step: int = 10) -> list[Any]:
    """Return all stride-one windows from node-first ``[N,T,F]`` data."""

    if getattr(T, "ndim", None) != 3:
        raise ValueError("T must have shape [node,time,feature]")
    if step < 1:
        raise ValueError("step must be positive")
    if step > T.shape[1]:
        return []
    return [T[:, start : start + step, :] for start in range(T.shape[1] - step + 1)]


def temporal_train_val_test_split(
    data: np.ndarray | torch.Tensor,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    *,
    eps: float = 1e-8,
) -> tuple[
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    np.ndarray | torch.Tensor,
    dict[str, Any],
]:
    """Create contiguous splits normalized with training statistics only."""

    if getattr(data, "ndim", None) != 3:
        raise ValueError("data must have shape [time,node,feature]")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train and validation fractions must leave a test split")

    length = int(data.shape[0])
    train_end = int(length * train_fraction)
    val_end = train_end + int(length * val_fraction)
    if train_end < 1 or val_end <= train_end or val_end >= length:
        raise ValueError(
            "split fractions produce an empty train, validation, or test set"
        )

    if isinstance(data, torch.Tensor):
        work = data.float()
        mean = work[:train_end].mean(dim=0, keepdim=True)
        std = work[:train_end].std(dim=0, keepdim=True, unbiased=False)
        std = std.clamp_min(eps)
        normalized = (work - mean) / std
        mean_meta = mean.squeeze(0).detach().cpu().tolist()
        std_meta = std.squeeze(0).detach().cpu().tolist()
    else:
        work = np.asarray(data, dtype=np.float32)
        mean = work[:train_end].mean(axis=0, keepdims=True)
        std = work[:train_end].std(axis=0, keepdims=True)
        std = np.maximum(std, eps)
        normalized = (work - mean) / std
        mean_meta = mean.squeeze(0).tolist()
        std_meta = std.squeeze(0).tolist()

    metadata = {
        "split_rule": (
            "contiguous_70_15_15"
            if (train_fraction, val_fraction) == (0.70, 0.15)
            else "contiguous_fractional"
        ),
        "normalization_fit": "train_only",
        "boundaries": [0, train_end, val_end, length],
        "mean": mean_meta,
        "std": std_meta,
    }
    return (
        normalized[:train_end],
        normalized[train_end:val_end],
        normalized[val_end:],
        metadata,
    )


def preprocess_data(
    data: np.ndarray | torch.Tensor, *, eps: float = 1e-8
) -> np.ndarray | torch.Tensor:
    """Z-score each node-feature time series for legacy single-array workflows."""

    if getattr(data, "ndim", None) != 3:
        raise ValueError("data must have shape [time,node,feature]")
    if isinstance(data, torch.Tensor):
        work = data.float()
        mean = work.mean(dim=0, keepdim=True)
        std = work.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
        return (work - mean) / std
    work = np.asarray(data, dtype=np.float32)
    mean = work.mean(axis=0, keepdims=True)
    std = np.maximum(work.std(axis=0, keepdims=True), eps)
    return (work - mean) / std


def simple_batch_generator(
    data: torch.Tensor,
    bs: int,
    input_step: int = 1,
    pred_step: int = 1,
    *,
    shuffle: bool = True,
    seed: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield sliding prediction windows as ``[B,N,T,F]`` tensors."""

    if not isinstance(data, torch.Tensor) or data.ndim != 3:
        raise ValueError("data must be a torch tensor with shape [time,node,feature]")
    if bs < 1 or input_step < 1 or pred_step < 1:
        raise ValueError("bs, input_step, and pred_step must be positive")

    indices = np.arange(input_step, data.size(0) - pred_step + 1)
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)
    for start in range(0, len(indices), bs):
        current = indices[start : start + bs]
        x = torch.stack(
            [data[t - input_step : t].permute(1, 0, 2) for t in current],
            dim=0,
        )
        y = torch.stack(
            [data[t : t + pred_step].permute(1, 0, 2) for t in current],
            dim=0,
        )
        yield x, y


def _graph_values(graph: torch.Tensor, ignore_diagonal: bool) -> torch.Tensor:
    if graph.ndim < 2:
        raise ValueError("graph must have at least two dimensions")
    if not ignore_diagonal:
        # Reported dynamic graphs are [B,N,N,T]; elementwise penalties accept
        # either time layout. Square final node axes are needed only for masking.
        return graph.reshape(-1)
    if graph.size(-1) != graph.size(-2):
        raise ValueError("off-diagonal masking requires square final node axes")
    mask = ~torch.eye(graph.size(-1), device=graph.device, dtype=torch.bool)
    return graph[..., mask].reshape(-1)


def loss_sparsity(
    graph: torch.Tensor,
    sparsity_type: str = "l1",
    epsilon: float = 1e-4,
    *,
    ignore_diagonal: bool = False,
) -> torch.Tensor:
    values = _graph_values(graph, ignore_diagonal)
    if sparsity_type == "l1":
        return values.abs().mean()
    if sparsity_type == "log_sum":
        return torch.log(values.abs() / epsilon + 1.0).mean()
    if sparsity_type == "l1/2":
        return torch.sqrt(values.abs() + epsilon).mean()
    if sparsity_type == "l2":
        return values.square().mean()
    raise ValueError("sparsity_type must be l1, log_sum, l1/2, or l2")


def loss_entropy(
    graph: torch.Tensor,
    eps: float = 1e-8,
    *,
    ignore_diagonal: bool = False,
) -> torch.Tensor:
    probabilities = graph.clamp_min(eps)
    terms = probabilities * probabilities.log()
    if ignore_diagonal:
        if graph.ndim < 2 or graph.size(-1) != graph.size(-2):
            raise ValueError(
                "off-diagonal entropy requires square node axes in the final dimensions"
            )
        mask = ~torch.eye(graph.size(-1), device=graph.device, dtype=torch.bool)
        terms = terms.masked_fill(~mask, 0.0)
    return -terms.sum(dim=-1).mean()


def _reported_kl(x: torch.Tensor, target: torch.Tensor | float) -> torch.Tensor:
    epsilon = 1e-6
    return torch.mean(x * torch.log((x + epsilon) / target))


def reported_divergence_loss(
    inputs: torch.Tensor,
    divergence_type: str = "entropy",
    rho: float = 0.1,
) -> torch.Tensor:
    """Exact divergence behavior used by the reported training scripts."""

    epsilon = 1e-6
    probabilities = inputs.abs().mean(dim=-1).mean(dim=0)
    kind = divergence_type.upper()
    if kind == "ENTROPY":
        return -(probabilities * torch.log(probabilities + epsilon)).mean()
    if kind == "JS":
        midpoint = (float(rho) + probabilities) / 2.0
        return 0.5 * _reported_kl(probabilities, midpoint) + 0.5 * _reported_kl(
            probabilities.new_tensor(float(rho)), midpoint
        )
    if kind == "KL":
        return _reported_kl(probabilities, float(rho))
    raise ValueError("divergence_type must be entropy, KL, or JS")


def _bernoulli_kl(
    first: torch.Tensor, second: torch.Tensor, eps: float
) -> torch.Tensor:
    first = first.clamp(eps, 1.0 - eps)
    second = second.clamp(eps, 1.0 - eps)
    return first * torch.log(first / second) + (1.0 - first) * torch.log(
        (1.0 - first) / (1.0 - second)
    )


def paper_divergence_loss(
    inputs: torch.Tensor,
    divergence_type: str = "KL",
    rho: float = 0.1,
    *,
    eps: float = 1e-6,
    ignore_diagonal: bool = True,
) -> torch.Tensor:
    """Bernoulli divergence including both edge and non-edge terms."""

    probabilities = _graph_values(inputs.abs(), ignore_diagonal).clamp(eps, 1.0 - eps)
    target = torch.full_like(probabilities, float(rho)).clamp(eps, 1.0 - eps)
    kind = divergence_type.upper()
    if kind == "ENTROPY":
        return -(
            probabilities * torch.log(probabilities)
            + (1.0 - probabilities) * torch.log(1.0 - probabilities)
        ).mean()
    if kind == "KL":
        return _bernoulli_kl(probabilities, target, eps).mean()
    if kind == "JS":
        midpoint = 0.5 * (probabilities + target)
        return 0.5 * (
            _bernoulli_kl(probabilities, midpoint, eps).mean()
            + _bernoulli_kl(target, midpoint, eps).mean()
        )
    raise ValueError("divergence_type must be entropy, KL, or JS")


def loss_diversity(
    inputs: torch.Tensor,
    divergence_type: str = "entropy",
    rho: float = 0.1,
    *,
    behavior_mode: BehaviorMode | str = BehaviorMode.REPORTED_EXPERIMENT,
    ignore_diagonal: bool | None = None,
) -> torch.Tensor:
    mode = BehaviorMode(behavior_mode)
    if mode is BehaviorMode.REPORTED_EXPERIMENT:
        if ignore_diagonal:
            inputs = _graph_values(inputs, True)
        return reported_divergence_loss(inputs, divergence_type, rho)
    if ignore_diagonal is None:
        ignore_diagonal = True
    return paper_divergence_loss(
        inputs,
        divergence_type,
        rho,
        ignore_diagonal=ignore_diagonal,
    )


def _as_numpy(value: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _metric_vectors(
    adj_true: np.ndarray | torch.Tensor,
    graph: np.ndarray | torch.Tensor,
    ignore_diagonal: bool,
) -> tuple[np.ndarray, np.ndarray]:
    truth = np.abs(_as_numpy(adj_true)).astype(np.float64)
    score = np.abs(_as_numpy(graph)).astype(np.float64)
    if (
        truth.shape != score.shape
        or truth.ndim != 2
        or truth.shape[0] != truth.shape[1]
    ):
        raise ValueError("adj_true and graph must be same-shape square matrices")
    if ignore_diagonal:
        mask = ~np.eye(truth.shape[0], dtype=bool)
        truth = truth[mask]
        score = score[mask]
    return (truth.reshape(-1) > 0.5).astype(np.int64), score.reshape(-1)


def graph_roc_auc(
    adj_true: np.ndarray | torch.Tensor | None,
    graph: np.ndarray | torch.Tensor,
    ignore_diagonal: bool = False,
) -> float | None:
    if adj_true is None:
        return None
    truth, score = _metric_vectors(adj_true, graph, ignore_diagonal)
    if np.unique(truth).size < 2:
        return None
    return float(roc_auc_score(truth, score))


def graph_eval_metrics(
    adj_true: np.ndarray | torch.Tensor | None,
    graph: np.ndarray | torch.Tensor,
    threshold: float = 0.1,
    ignore_diagonal: bool = False,
) -> dict[str, float] | None:
    if adj_true is None:
        return None
    truth, score = _metric_vectors(adj_true, graph, ignore_diagonal)
    predicted = (score > threshold).astype(np.int64)
    roc_auc = (
        float(roc_auc_score(truth, score))
        if np.unique(truth).size > 1
        else float("nan")
    )
    pr_auc = (
        float(average_precision_score(truth, score))
        if np.unique(truth).size > 1
        else float("nan")
    )
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "F1": float(f1_score(truth, predicted, zero_division=0)),
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
    }


def _offdiag_mask(num_nodes: int, device: torch.device) -> torch.Tensor:
    return ~torch.eye(num_nodes, device=device, dtype=torch.bool)


def _zscore_graph(
    graph: torch.Tensor, ignore_diagonal: bool = True, eps: float = 1e-6
) -> torch.Tensor:
    graph = torch.nan_to_num(graph.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if not ignore_diagonal:
        mean = graph.mean(dim=(-2, -1), keepdim=True)
        std = graph.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(eps)
        return (graph - mean) / std
    values = graph[..., _offdiag_mask(graph.size(-1), graph.device)]
    mean = values.mean(dim=-1, keepdim=True)
    std = values.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
    while mean.ndim < graph.ndim:
        mean = mean.unsqueeze(-1)
        std = std.unsqueeze(-1)
    return (graph - mean) / std


def _coarsen_batch_graph(
    graph: torch.Tensor, S_m: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    assignment = S_m.float().to(graph.device)
    mass = assignment.sum(dim=0).clamp_min(eps)
    if graph.ndim == 2:
        flow = assignment.t() @ graph @ assignment
    elif graph.ndim == 3:
        flow = torch.einsum("ik,bij,jl->bkl", assignment, graph, assignment)
    else:
        raise ValueError("graph must have shape [N,N] or [B,N,N]")
    coarse = flow / (mass[:, None] * mass[None, :]).clamp_min(eps)
    eye = torch.eye(coarse.size(-1), device=coarse.device, dtype=coarse.dtype)
    return coarse * (1.0 - eye)


def teacher_consistency_loss(
    graph_for_loss: torch.Tensor,
    S_m: torch.Tensor,
    teacher_A: np.ndarray | torch.Tensor | None = None,
    lambda_teacher_node: float = 0.0,
    lambda_teacher_hier: float = 0.0,
    ignore_diagonal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if teacher_A is None or (lambda_teacher_node <= 0.0 and lambda_teacher_hier <= 0.0):
        zero = torch.zeros((), device=graph_for_loss.device, dtype=graph_for_loss.dtype)
        return zero, zero, zero

    teacher = torch.as_tensor(
        teacher_A, device=graph_for_loss.device, dtype=graph_for_loss.dtype
    ).detach()
    teacher = torch.nan_to_num(teacher, nan=0.0, posinf=0.0, neginf=0.0)
    graph_z = _zscore_graph(graph_for_loss, ignore_diagonal)
    teacher_z = _zscore_graph(teacher, ignore_diagonal)
    zero = torch.zeros((), device=graph_for_loss.device, dtype=graph_for_loss.dtype)
    node_loss = (
        F.mse_loss(graph_z, teacher_z.expand_as(graph_z))
        if lambda_teacher_node > 0.0
        else zero
    )
    hierarchy_loss = zero
    if lambda_teacher_hier > 0.0:
        current_h = _coarsen_batch_graph(graph_for_loss, S_m)
        teacher_h = _coarsen_batch_graph(teacher, S_m)
        hierarchy_loss = F.mse_loss(
            _zscore_graph(current_h, ignore_diagonal),
            _zscore_graph(teacher_h, ignore_diagonal).expand_as(current_h),
        )
    total = lambda_teacher_node * node_loss + lambda_teacher_hier * hierarchy_loss
    return total, node_loss.detach(), hierarchy_loss.detach()


def load_state_dict_safe(
    model_file: str | Path, device: str | torch.device = "cpu"
) -> Mapping[str, torch.Tensor]:
    try:
        payload = torch.load(model_file, map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "this release requires torch.load(weights_only=True); do not load "
            "untrusted legacy pickle checkpoints"
        ) from exc
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint payload must be a mapping")
    return payload


def _extract_state_dict(payload: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    for key in ("state_dict", "model_state_dict", "model"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    return payload  # type: ignore[return-value]


def _normalize_checkpoint_key(key: str) -> str:
    normalized = key
    for prefix in ("module.", "model."):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
    return normalized


def _is_core_checkpoint_key(key: str) -> bool:
    return key in {"H0", "F0"} or key.startswith(
        ("NR.gcn_", "CR.", "fc_out.", "f1.", "f2.")
    )


def load_legacy_checkpoint(
    model: torch.nn.Module,
    checkpoint: str | Path | Mapping[str, Any],
    device: str | torch.device = "cpu",
    *,
    strict_core: bool = True,
) -> CheckpointMigrationReport:
    """Load a historical checkpoint and return a complete migration report."""

    payload = (
        load_state_dict_safe(checkpoint, device)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    source_state = _extract_state_dict(payload)
    target_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    renamed: list[str] = []
    ignored: list[str] = []
    unexpected: list[str] = []

    for original_key, value in source_state.items():
        if not isinstance(original_key, str) or not isinstance(value, torch.Tensor):
            ignored.append(str(original_key))
            continue
        key = _normalize_checkpoint_key(original_key)
        if key != original_key:
            renamed.append(f"{original_key} -> {key}")
        if key not in target_state:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(target_state[key].shape):
            ignored.append(
                f"{key}: checkpoint{tuple(value.shape)} != model{tuple(target_state[key].shape)}"
            )
            continue
        compatible[key] = value

    missing = sorted(set(target_state) - set(compatible))
    missing_core = [key for key in missing if _is_core_checkpoint_key(key)]
    if strict_core and missing_core:
        raise RuntimeError("missing core checkpoint keys: " + ", ".join(missing_core))

    model.load_state_dict(compatible, strict=False)
    return {
        "loaded": sorted(compatible),
        "renamed": sorted(renamed),
        "ignored": sorted(ignored),
        "missing": missing,
        "unexpected": sorted(unexpected),
    }


def estimate_static_graph_from_model(
    model: torch.nn.Module,
    data: torch.Tensor,
    S_m: torch.Tensor,
    batch_size: int,
    input_step: int,
    pred_step: int,
    device: str | torch.device,
) -> torch.Tensor:
    model.eval()
    graph_sum: torch.Tensor | None = None
    graph_count = 0
    with torch.no_grad():
        for x, _ in simple_batch_generator(
            data, batch_size, input_step, pred_step, shuffle=False
        ):
            output = model(x.to(device), S_m.to(device), structured=True)
            current_sum = output.raw_graph.sum(dim=(0, 1))
            graph_sum = current_sum if graph_sum is None else graph_sum + current_sum
            graph_count += output.raw_graph.size(0) * output.raw_graph.size(1)
    if graph_sum is None:
        raise ValueError("no windows were generated while estimating the graph")
    return graph_sum / graph_count


def estimate_dynamic_graph_from_model(
    model: torch.nn.Module,
    data_loader: Any,
    S_m: torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor:
    model.eval()
    graph_sum: torch.Tensor | None = None
    graph_count = 0
    with torch.no_grad():
        for batch in data_loader:
            data = batch[0] if isinstance(batch, (tuple, list)) else batch
            inputs = data.to(device)[:, :, :-1, :]
            output = model(inputs, S_m.to(device), structured=True)
            current_sum = output.raw_graph.sum(dim=(0, 1))
            graph_sum = current_sum if graph_sum is None else graph_sum + current_sum
            graph_count += output.raw_graph.size(0) * output.raw_graph.size(1)
    if graph_sum is None:
        raise ValueError("data_loader did not provide any batches")
    return graph_sum / graph_count


def save_json(payload: Mapping[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a causal-base YAML configuration."""

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a mapping")
    if not payload.get("dataset_id"):
        raise ValueError("configuration must contain a non-empty dataset_id")
    payload.setdefault("schema_version", 1)
    payload.setdefault("seed", 620)
    payload["behavior_mode"] = BehaviorMode(payload.get("behavior_mode")).value
    model = payload.get("model")
    if not isinstance(model, dict):
        raise ValueError("configuration must contain a model mapping")
    for key in ("in_dim", "hid_dim", "num_nodes", "num_regions"):
        if key not in model:
            raise ValueError(f"configuration model is missing {key!r}")
    model.setdefault("do_prob", 0.0)
    model.setdefault("concat_h", False)
    model.setdefault("node_share", False)
    model.setdefault("adj_message_mode", "row_norm")
    model.setdefault("adj_loss_mode", "raw")
    model.setdefault("adj_sigmoid_tau", 1.0)
    training = payload.setdefault("training", {})
    if not isinstance(training, dict):
        raise ValueError("configuration training must be a mapping")
    training.setdefault("input_step", 1)
    training.setdefault("pred_step", 1)
    training.setdefault("selection_metric", "val_loss")
    training.setdefault("adj_sigmoid_tau_end", None)
    training.setdefault("adj_sigmoid_tau_warmup", 0)
    training.setdefault("validation_graph_stability_weight", 1.0)
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("configuration must contain a data mapping")
    for key in ("timeseries", "assignment"):
        if not data.get(key):
            raise ValueError(f"configuration data is missing {key!r}")
    return payload


def claim_behavior_output_dir(
    output_dir: str | Path, behavior_mode: BehaviorMode | str
) -> Path:
    """Prevent reported and equation-only runs from sharing a result directory."""

    mode = BehaviorMode(behavior_mode).value
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "behavior_mode.txt"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() != mode:
        raise ValueError(
            "output directory already belongs to a different behavior_mode"
        )
    marker.write_text(mode + "\n", encoding="utf-8")
    return destination


__all__ = [
    "BehaviorMode",
    "CheckpointMigrationReport",
    "time_split",
    "temporal_train_val_test_split",
    "preprocess_data",
    "simple_batch_generator",
    "loss_sparsity",
    "loss_entropy",
    "reported_divergence_loss",
    "paper_divergence_loss",
    "loss_diversity",
    "graph_roc_auc",
    "graph_eval_metrics",
    "teacher_consistency_loss",
    "load_state_dict_safe",
    "load_legacy_checkpoint",
    "estimate_static_graph_from_model",
    "estimate_dynamic_graph_from_model",
    "set_random_seed",
    "save_json",
    "sha256_file",
    "load_yaml_config",
    "claim_behavior_output_dir",
]


def normalize_projection_mode(mode: str) -> tuple[str, bool]:
    """Return public mode and whether the deprecated ``block_mean`` alias moved."""

    name = str(mode).lower()
    if name == "block_mean":
        warnings.warn(
            "projection mode 'block_mean' is deprecated; use 'btr'",
            DeprecationWarning,
            stacklevel=2,
        )
        return "btr", True
    if name in {"strict", "btr"}:
        return name, False
    raise ValueError("projection mode must be strict or btr")


def chunk_starts(
    transitions: int,
    length: int,
    stride: int,
    reset_boundaries: Sequence[int] | None = None,
) -> list[int]:
    """Return complete chunk starts without crossing sequence reset boundaries."""

    transitions = int(transitions)
    length = int(length)
    stride = int(stride)
    if transitions < 0 or length < 1 or stride < 1:
        raise ValueError("transitions must be nonnegative; length/stride positive")
    boundaries = (
        [0, transitions]
        if reset_boundaries is None
        else [int(v) for v in reset_boundaries]
    )
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != transitions
        or any(left >= right for left, right in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("reset_boundaries must increase from 0 to transitions")
    starts: list[int] = []
    for begin, end in zip(boundaries, boundaries[1:]):
        last = end - length
        if last < begin:
            continue
        segment = list(range(begin, last + 1, stride))
        if not segment or segment[-1] != last:
            segment.append(last)
        starts.extend(segment)
    return starts


def probability_logit(value: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Stable probability-to-logit transform without changing graph scale."""

    if not 0.0 < float(eps) < 0.5:
        raise ValueError("eps must be between 0 and 0.5")
    probability = torch.as_tensor(value)
    if not torch.is_floating_point(probability):
        probability = probability.to(torch.float32)
    if (
        not torch.isfinite(probability).all()
        or torch.any(probability < 0.0)
        or torch.any(probability > 1.0)
    ):
        raise ValueError("probability must be finite and lie in [0,1]")
    return torch.logit(probability.clamp(float(eps), 1.0 - float(eps)))


__all__ = [
    "chunk_starts",
    "normalize_projection_mode",
    "probability_logit",
]


def make_contiguous_assignment(
    num_nodes: int, num_regions: int, device=None, dtype=torch.float32
):
    """Fixed weak-prior grouping by node index; the last group takes the remainder.

    This returns a non-trainable one-hot [node, region] matrix. It does not use
    anatomical labels and is separate from learned Power-initialized assignments.
    """
    if not isinstance(num_nodes, int) or not isinstance(num_regions, int):
        raise TypeError("num_nodes and num_regions must be integers")
    if not 1 <= num_regions <= num_nodes:
        raise ValueError("require 1 <= num_regions <= num_nodes")
    assignment = torch.zeros((num_nodes, num_regions), device=device, dtype=dtype)
    width = num_nodes // num_regions
    for region in range(num_regions):
        start = region * width
        end = (region + 1) * width if region < num_regions - 1 else num_nodes
        assignment[start:end, region] = 1.0
    return assignment


__all__ += [
    "make_contiguous_assignment",
    "normalize_projection_mode",
    "chunk_starts",
    "probability_logit",
]


def scheduled_adj_sigmoid_tau(epoch, total_epochs, tau_start=1.0, tau_end=None, tau_warmup=0):
    if tau_end is None:
        return float(tau_start)
    epoch = max(int(epoch), 1)
    total_epochs = max(int(total_epochs), 1)
    tau_warmup = max(int(tau_warmup), 0)
    if epoch <= tau_warmup:
        return float(tau_start)
    decay_start = tau_warmup + 1
    if total_epochs <= decay_start:
        return float(tau_start)
    alpha = min(max((epoch - decay_start) / max(total_epochs - decay_start, 1), 0.0), 1.0)
    return float(tau_start) + alpha * (float(tau_end) - float(tau_start))
