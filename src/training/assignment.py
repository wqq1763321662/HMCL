"""Deterministic, validation-selected optimization of a static assignment."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import sklearn
import torch

from src.features.causal_behavior import FeaturePackage

from model import DifferentiableHierarchy, DifferentiableResult
from src.hierarchy.initialization import formal_spectral_discrete_logits, release_variant_spectral_logits
from src.hierarchy.losses import (
    balance_loss,
    block_reconstruction_loss,
    entropy_loss,
    feature_compactness_loss,
    finalize_assignment,
    orthogonality_loss,
    spectral_smooth_loss,
)


MAIN_WEIGHTS = {
    "spectral": 0.50,
    "balance": 0.20,
    "orthogonality": 0.05,
    "entropy": 0.01,
    "block": 0.0,
    "feature": 0.0,
}
CONFIG_FIELDS = {
    "schema_version",
    "behavior_mode",
    "experiment_role",
    "status",
    "seed",
    "initialization",
    "training",
    "loss_weights",
    "selection",
}
CHECKPOINT_FORMAT = "hbcl.differentiable.checkpoint.v2"
ARTIFACT_MANIFEST_FORMAT = "hbcl.differentiable.artifacts.v1"
FORMAL_V2_SOURCE = {
    "relative_path": "experiment/NetSims/hierarchy1/hsl2_v2/code/v2_methods.py",
    "sha256": "80f8bd493fdfaca5c5ae06dc23beef90051f1ba18b468c78beeba004caa5afdf",
    "function": "_labels_from_spectral + _init_logits",
}


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_ready(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


def _canonical_hash(value: Any) -> str:
    data = json.dumps(
        _json_ready(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _exact_fields(value: Mapping[str, Any], expected: set[str], path: str) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing:
        raise ValueError(f"{path} missing field(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"unknown {path} field(s): {', '.join(unknown)}")


def _reject_supervised(value: Any, path: str = "config") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            lowered = str(key).lower()
            if (
                lowered in {"reference", "labels", "ari", "nmi", "ground_truth"}
                or lowered.startswith("reference_")
                or lowered.endswith("_labels")
            ):
                raise ValueError(f"supervised field {path}.{key} is forbidden")
            _reject_supervised(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_supervised(item, f"{path}[{index}]")


def validate_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a strict resolved copy; no behavior-affecting defaults are added."""

    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    _exact_fields(config, CONFIG_FIELDS, "config")
    resolved = copy.deepcopy(dict(config))
    if resolved["schema_version"] != 1:
        raise ValueError("config.schema_version must be 1")
    if resolved["behavior_mode"] not in {
        "reported_experiment",
        "paper_equation",
        "release_variant",
    }:
        raise ValueError("config.behavior_mode is unsupported")
    if resolved["experiment_role"] not in {"main", "ablation"}:
        raise ValueError("config.experiment_role must be main or ablation")
    if not isinstance(resolved["status"], str) or not resolved["status"]:
        raise ValueError("config.status must be a non-empty string")
    if not isinstance(resolved["seed"], int) or resolved["seed"] < 0:
        raise ValueError("config.seed must be a nonnegative integer")

    initialization = resolved["initialization"]
    if not isinstance(initialization, Mapping):
        raise ValueError("config.initialization must be a mapping")
    _exact_fields(initialization, {"mode", "scale", "noise"}, "config.initialization")
    init_mode = initialization["mode"]
    if init_mode not in {"formal_spectral_discrete", "release_relaxed_eigenspace"}:
        raise ValueError("config.initialization.mode is unsupported")
    if resolved["behavior_mode"] == "release_variant":
        if init_mode != "release_relaxed_eigenspace":
            raise ValueError(
                "release_variant requires release_relaxed_eigenspace initialization"
            )
    elif init_mode != "formal_spectral_discrete":
        raise ValueError(
            "release_relaxed_eigenspace initialization requires behavior_mode release_variant"
        )
    if float(initialization["scale"]) <= 0.0 or float(initialization["noise"]) < 0.0:
        raise ValueError("initialization scale/noise are invalid")

    training = resolved["training"]
    if not isinstance(training, Mapping):
        raise ValueError("config.training must be a mapping")
    _exact_fields(
        training,
        {
            "epochs",
            "lr",
            "weight_decay",
            "temperature_start",
            "temperature_end",
            "gradient_clip",
        },
        "config.training",
    )
    if not isinstance(training["epochs"], int) or training["epochs"] < 0:
        raise ValueError("src.training.epochs must be a nonnegative integer")
    if float(training["lr"]) <= 0.0 or float(training["weight_decay"]) < 0.0:
        raise ValueError("training lr/weight_decay are invalid")
    if (
        float(training["temperature_start"]) <= 0.0
        or float(training["temperature_end"]) <= 0.0
        or float(training["gradient_clip"]) <= 0.0
    ):
        raise ValueError("training temperatures and gradient_clip must be positive")

    weights = resolved["loss_weights"]
    if not isinstance(weights, Mapping):
        raise ValueError("config.loss_weights must be a mapping")
    _exact_fields(weights, set(MAIN_WEIGHTS), "config.loss_weights")
    normalized = {name: float(weights[name]) for name in MAIN_WEIGHTS}
    if any(not np.isfinite(value) or value < 0.0 for value in normalized.values()):
        raise ValueError("loss weights must be finite and nonnegative")
    if not any(value > 0.0 for value in normalized.values()):
        raise ValueError("at least one loss weight must be positive")
    if resolved["experiment_role"] == "main" and normalized != MAIN_WEIGHTS:
        raise ValueError(
            "main weights must be exact and block and feature must both be zero"
        )
    resolved["loss_weights"] = normalized

    selection = resolved["selection"]
    if not isinstance(selection, Mapping):
        raise ValueError("config.selection must be a mapping")
    _exact_fields(selection, {"metric", "source"}, "config.selection")
    if selection != {"metric": "val_projection_mse", "source": "validation_only"}:
        raise ValueError("selection must be validation_only:val_projection_mse")
    _reject_supervised(resolved)
    return resolved


def _validate_immediate_manifest(
    manifest: Any, arrays: Mapping[str, np.ndarray]
) -> dict[str, Any] | None:
    if manifest is None:
        return None
    if not isinstance(manifest, Mapping):
        raise ValueError("differentiable_input_manifest must be a mapping")
    _exact_fields(
        manifest,
        {"manifest_sha256", "metadata_relative_path", "metadata_sha256", "arrays"},
        "differentiable_input_manifest",
    )
    for field in ("manifest_sha256", "metadata_sha256"):
        value = str(manifest[field]).lower()
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"differentiable_input_manifest.{field} is invalid")
    entries = manifest["arrays"]
    if not isinstance(entries, Mapping) or set(entries) != set(arrays):
        raise ValueError("differentiable_input_manifest.arrays is incomplete")
    for name, array in arrays.items():
        entry = entries[name]
        if not isinstance(entry, Mapping):
            raise ValueError(f"differentiable_input_manifest.arrays.{name} is invalid")
        _exact_fields(
            entry,
            {"relative_path", "sha256", "dtype", "shape", "key"},
            f"differentiable_input_manifest.arrays.{name}",
        )
        if str(entry["dtype"]) != str(array.dtype) or list(entry["shape"]) != list(
            array.shape
        ):
            raise ValueError(
                f"differentiable_input_manifest arrays.{name} dtype/shape mismatch"
            )
        declared = str(entry["sha256"]).lower()
        if len(declared) != 64 or any(
            char not in "0123456789abcdef" for char in declared
        ):
            raise ValueError(
                f"differentiable_input_manifest arrays.{name} SHA256 is invalid"
            )
    return copy.deepcopy(dict(manifest))


def _validate_feature_package(features: FeaturePackage) -> dict[str, Any]:
    if not isinstance(features, FeaturePackage):
        raise ValueError("features must be cluster.module.FeaturePackage")
    arrays = {
        "graphs": np.asarray(features.graphs),
        "X_graph": np.asarray(features.X_graph),
        "X_hidden": np.asarray(features.X_hidden),
        "X_node": np.asarray(features.X_node),
        "W_node": np.asarray(features.W_node),
    }
    nodes = arrays["X_node"].shape[0] if arrays["X_node"].ndim == 2 else -1
    if (
        nodes < 1
        or arrays["graphs"].ndim != 3
        or arrays["graphs"].shape[1:] != (nodes, nodes)
        or arrays["X_graph"].ndim != 2
        or arrays["X_graph"].shape[0] != nodes
        or arrays["X_hidden"].ndim != 2
        or arrays["X_hidden"].shape[0] != nodes
        or arrays["W_node"].shape != (nodes, nodes)
    ):
        raise ValueError("FeaturePackage array shapes are incompatible")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("FeaturePackage arrays must be finite")
    metadata = features.metadata
    if not isinstance(metadata, Mapping) or metadata.get("schema_version") != 2:
        raise ValueError("FeaturePackage metadata schema_version must be 2")
    if metadata.get("normalization_fit") != "train_only":
        raise ValueError("FeaturePackage normalization must be train_only")
    split_value = metadata.get("split_indices")
    if not isinstance(split_value, Mapping) or set(split_value) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("FeaturePackage requires train/validation/test split_indices")
    splits: dict[str, list[int]] = {}
    seen: set[int] = set()
    for name in ("train", "validation", "test"):
        value = split_value[name]
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(index, int) for index in value)
        ):
            raise ValueError(f"FeaturePackage split_indices.{name} is invalid")
        if any(index < 0 or index >= arrays["graphs"].shape[0] for index in value):
            raise ValueError(f"FeaturePackage split_indices.{name} is out of range")
        if seen.intersection(value):
            raise ValueError("FeaturePackage split indices overlap")
        seen.update(value)
        splits[name] = list(value)
    if seen != set(range(arrays["graphs"].shape[0])):
        raise ValueError("FeaturePackage splits must partition all graph samples")
    provenance = metadata.get("source_provenance")
    required = {
        "schema_version",
        "dataset_id",
        "graph_direction",
        "raw_graph_normalization",
        "message_graph_normalization",
        "time_semantics",
        "arrays",
        "upstream_export",
    }
    if not isinstance(provenance, Mapping) or not required.issubset(provenance):
        raise ValueError("FeaturePackage requires complete source provenance")
    if (
        provenance["graph_direction"] != "source_to_target"
        or provenance["raw_graph_normalization"] != "sigmoid_probability"
        or provenance["message_graph_normalization"] != "row_sum"
    ):
        raise ValueError("FeaturePackage source graph semantics are unsupported")
    upstream = provenance["upstream_export"]
    if (
        not isinstance(upstream, Mapping)
        or upstream.get("checkpoint_kind") != "best_validation"
        or not str(upstream.get("selection_rule", "")).startswith("validation_only:")
        or len(str(upstream.get("checkpoint_sha256", ""))) != 64
    ):
        raise ValueError("FeaturePackage upstream checkpoint provenance is invalid")
    immediate = _validate_immediate_manifest(
        metadata.get("differentiable_input_manifest"), arrays
    )
    descriptor = {
        "arrays": {name: _array_hash(value) for name, value in arrays.items()},
        "metadata": metadata,
    }
    return {
        "arrays": arrays,
        "splits": splits,
        "source_provenance": copy.deepcopy(dict(provenance)),
        "immediate_input_manifest": immediate,
        "feature_package_sha256": _canonical_hash(descriptor),
        "num_nodes": nodes,
    }


def _config_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    # Includes epochs: the complete temperature horizon is immutable on resume.
    return copy.deepcopy(dict(config))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _capture_rng_state() -> dict[str, Any]:
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": state[0],
            "keys": torch.from_numpy(state[1].astype(np.int64, copy=True)),
            "position": int(state[2]),
            "has_gauss": int(state[3]),
            "cached_gaussian": float(state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
    }


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    if not isinstance(state, Mapping) or set(state) != {"python", "numpy", "torch_cpu"}:
        raise ValueError("resume checkpoint RNG state is incomplete")
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    if not isinstance(numpy_state, Mapping):
        raise ValueError("resume checkpoint NumPy RNG state is invalid")
    keys = torch.as_tensor(numpy_state["keys"]).cpu().numpy().astype(np.uint32)
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            keys,
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(torch.as_tensor(state["torch_cpu"], dtype=torch.uint8).cpu())


def _temperature(training: Mapping[str, Any], epoch: int) -> float:
    total = int(training["epochs"])
    if epoch <= 0 or total <= 1:
        return float(training["temperature_start"])
    fraction = min(1.0, max(0.0, (epoch - 1) / (total - 1)))
    return float(training["temperature_start"]) + fraction * (
        float(training["temperature_end"]) - float(training["temperature_start"])
    )


def _schedule_state(training: Mapping[str, Any], epoch: int) -> dict[str, Any]:
    return {
        "kind": "linear_temperature.v1",
        "total_horizon": int(training["epochs"]),
        "last_epoch": int(epoch),
        "temperature": float(_temperature(training, epoch)),
    }


def _components(
    model: DifferentiableHierarchy,
    features: FeaturePackage,
    splits: Mapping[str, list[int]],
    config: Mapping[str, Any],
    temperature: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    assignment = model(temperature)
    graphs = torch.as_tensor(
        np.asarray(features.graphs)[splits["train"]], dtype=torch.float32
    )
    affinity = torch.as_tensor(features.W_node, dtype=torch.float32)
    node_features = torch.as_tensor(features.X_node, dtype=torch.float32)
    weights = config["loss_weights"]
    zero = assignment.sum() * 0.0
    values = {
        "spectral": (
            spectral_smooth_loss(affinity, assignment)
            if weights["spectral"] > 0
            else zero
        ),
        "balance": balance_loss(assignment) if weights["balance"] > 0 else zero,
        "orthogonality": (
            orthogonality_loss(
                assignment,
                behavior_mode=(
                    "paper_equation"
                    if config["behavior_mode"] == "paper_equation"
                    else "reported_experiment"
                ),
            )
            if weights["orthogonality"] > 0
            else zero
        ),
        "entropy": entropy_loss(assignment) if weights["entropy"] > 0 else zero,
        "block": (
            block_reconstruction_loss(graphs, assignment)
            if weights["block"] > 0
            else zero
        ),
        "feature": (
            feature_compactness_loss(node_features, assignment)
            if weights["feature"] > 0
            else zero
        ),
    }
    total = zero
    for name, value in values.items():
        total = total + float(weights[name]) * value
    return total, values


def _projection_mse(
    features: FeaturePackage, indices: list[int], assignment: torch.Tensor
) -> float:
    graphs = torch.as_tensor(np.asarray(features.graphs)[indices], dtype=torch.float32)
    return float(block_reconstruction_loss(graphs, assignment).detach().cpu())


def _history_row(
    epoch: int,
    temperature: float,
    total: torch.Tensor,
    components: Mapping[str, torch.Tensor],
    val_proxy: float,
) -> dict[str, float | int]:
    return {
        "epoch": int(epoch),
        "temperature": float(temperature),
        "total": float(total.detach().cpu()),
        **{name: float(value.detach().cpu()) for name, value in components.items()},
        "val_proxy": float(val_proxy),
    }


def _resume_payload(
    *,
    epoch: int,
    last_logits: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    rng_state: Mapping[str, Any],
    schedule_state: Mapping[str, Any],
    initial_logits: torch.Tensor,
    best_logits: torch.Tensor,
    best_epoch: int,
    best_val: float,
    best_temperature: float,
    history: list[dict[str, float | int]],
    config: Mapping[str, Any],
    feature_info: Mapping[str, Any],
    num_clusters: int,
) -> dict[str, Any]:
    contract = _config_contract(config)
    return {
        "format_version": CHECKPOINT_FORMAT,
        "checkpoint_kind": "resume_state",
        "epoch": int(epoch),
        "model_state_dict": {"assignment.logits": last_logits.detach().cpu()},
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": dict(rng_state),
        "schedule_state": dict(schedule_state),
        "initial_logits": initial_logits.detach().cpu(),
        "best_logits": best_logits.detach().cpu(),
        "best_epoch": int(best_epoch),
        "best_val_proxy": float(best_val),
        "best_temperature": float(best_temperature),
        "history": history,
        "num_nodes": int(feature_info["num_nodes"]),
        "num_clusters": int(num_clusters),
        "config_contract": contract,
        "config_contract_sha256": _canonical_hash(contract),
        "feature_package_sha256": feature_info["feature_package_sha256"],
        "source_provenance": feature_info["source_provenance"],
        "immediate_input_manifest": feature_info["immediate_input_manifest"],
        "selection_source": "validation_only",
        "selection_metric": "val_projection_mse",
        "resolved_config": dict(config),
    }


def _inference_payload(
    *,
    best_logits: torch.Tensor,
    best_epoch: int,
    best_val: float,
    best_temperature: float,
    config: Mapping[str, Any],
    feature_info: Mapping[str, Any],
    num_clusters: int,
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT,
        "checkpoint_kind": "inference_best",
        "resumable": False,
        "model_state_dict": {"assignment.logits": best_logits.detach().cpu()},
        "temperature": float(best_temperature),
        "selected_epoch": int(best_epoch),
        "best_val_proxy": float(best_val),
        "num_nodes": int(feature_info["num_nodes"]),
        "num_clusters": int(num_clusters),
        "config_contract_sha256": _canonical_hash(_config_contract(config)),
        "feature_package_sha256": feature_info["feature_package_sha256"],
        "source_provenance": feature_info["source_provenance"],
        "immediate_input_manifest": feature_info["immediate_input_manifest"],
        "selection_source": "validation_only",
        "selection_metric": "val_projection_mse",
        "resolved_config": dict(config),
    }


def _load_resume(
    path: Path,
    *,
    config: Mapping[str, Any],
    feature_info: Mapping[str, Any],
    num_clusters: int,
) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"resume checkpoint does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            "resume checkpoint is not a trusted differentiable release checkpoint"
        ) from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("format_version") != CHECKPOINT_FORMAT
    ):
        raise ValueError("resume checkpoint schema is unsupported")
    if payload.get("checkpoint_kind") != "resume_state":
        raise ValueError("only checkpoint_kind=resume_state may resume training")
    if payload.get("config_contract_sha256") != _canonical_hash(
        _config_contract(config)
    ):
        raise ValueError("resume checkpoint/config semantic mismatch")
    if payload.get("feature_package_sha256") != feature_info["feature_package_sha256"]:
        raise ValueError("resume checkpoint provenance does not match FeaturePackage")
    if (
        int(payload.get("num_nodes", -1)) != int(feature_info["num_nodes"])
        or int(payload.get("num_clusters", -1)) != num_clusters
    ):
        raise ValueError("resume checkpoint assignment shape is incompatible")
    schedule = payload.get("schedule_state")
    if (
        not isinstance(schedule, Mapping)
        or schedule.get("kind") != "linear_temperature.v1"
        or int(schedule.get("total_horizon", -1)) != int(config["training"]["epochs"])
        or int(schedule.get("last_epoch", -1)) != int(payload.get("epoch", -2))
    ):
        raise ValueError("resume checkpoint temperature schedule is incompatible")
    if "rng_state" not in payload:
        raise ValueError("resume checkpoint RNG state is incomplete")
    return dict(payload)


def _write_history(path: Path, history: list[dict[str, float | int]]) -> None:
    fields = [
        "epoch",
        "temperature",
        "total",
        "spectral",
        "balance",
        "orthogonality",
        "entropy",
        "block",
        "feature",
        "val_proxy",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def _software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _write_artifact_manifest(destination: Path) -> None:
    files: dict[str, Any] = {}
    for path in sorted(destination.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        entry: dict[str, Any] = {
            "sha256": _file_hash(path),
            "size_bytes": int(path.stat().st_size),
        }
        if path.suffix == ".npy":
            array = np.load(path, allow_pickle=False)
            entry.update({"dtype": str(array.dtype), "shape": list(array.shape)})
        if path.name == "assignment_last.pt":
            entry["checkpoint_kind"] = "resume_state"
        elif path.name == "assignment_best.pt":
            entry["checkpoint_kind"] = "inference_best"
        files[path.name] = entry
    _write_json(
        destination / "artifact_manifest.json",
        {
            "schema_version": 1,
            "artifact_type": ARTIFACT_MANIFEST_FORMAT,
            "files": files,
        },
    )


def train_assignment(
    feature_package: FeaturePackage,
    num_clusters: int,
    config: Mapping[str, Any],
    output_dir: str | Path | None = None,
    *,
    resume_checkpoint: str | Path | None = None,
    stop_after_epoch: int | None = None,
) -> DifferentiableResult:
    """Optimize without labels; validation selects and test is evaluated after selection.

    ``training.epochs`` is the immutable temperature-schedule horizon.  Use
    ``stop_after_epoch`` for an interruption while keeping that horizon fixed.
    """

    resolved = validate_training_config(config)
    feature_info = _validate_feature_package(feature_package)
    nodes = int(feature_info["num_nodes"])
    if not 2 <= int(num_clusters) <= nodes:
        raise ValueError("num_clusters must be between 2 and the node count")
    source_mode = feature_info["source_provenance"]["upstream_export"].get(
        "behavior_mode"
    )
    if source_mode != resolved["behavior_mode"]:
        raise ValueError("FeaturePackage behavior_mode disagrees with training config")
    horizon = int(resolved["training"]["epochs"])
    target_epoch = horizon if stop_after_epoch is None else int(stop_after_epoch)
    if target_epoch < 0 or target_epoch > horizon:
        raise ValueError("stop_after_epoch must be within the configured total horizon")

    _set_seed(int(resolved["seed"]))
    init = resolved["initialization"]
    if init["mode"] == "formal_spectral_discrete":
        initial_logits = formal_spectral_discrete_logits(
            torch.as_tensor(feature_package.W_node),
            int(num_clusters),
            int(resolved["seed"]),
            node_features=torch.as_tensor(feature_package.X_node),
            scale=float(init["scale"]),
            noise=float(init["noise"]),
        )
        init_provenance = {
            "mode": "formal_spectral_discrete",
            "discretizer": "causal_owned_sklearn_spectral_exact_v2_parameters",
            "one_hot_scale": float(init["scale"]),
            "noise": float(init["noise"]),
            "seed": int(resolved["seed"]),
            "formal_source": FORMAL_V2_SOURCE,
            "external_cluster_execution_layer_used": False,
        }
    else:
        initial_logits = release_variant_spectral_logits(
            torch.as_tensor(feature_package.W_node),
            int(num_clusters),
            int(resolved["seed"]),
            scale=float(init["scale"]),
            noise=float(init["noise"]),
        )
        init_provenance = {
            "mode": "release_relaxed_eigenspace",
            "behavior_mode": "release_variant",
            "seed": int(resolved["seed"]),
            "external_cluster_execution_layer_used": False,
        }
    model = DifferentiableHierarchy(nodes, int(num_clusters), initial_logits)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(resolved["training"]["lr"]),
        weight_decay=float(resolved["training"]["weight_decay"]),
    )
    history: list[dict[str, float | int]] = []
    best_logits = initial_logits.detach().clone()
    best_epoch, best_val = 0, float("inf")
    best_temperature = float(resolved["training"]["temperature_start"])
    start_epoch, resume_epoch, resumed = 1, 0, False

    if resume_checkpoint is not None:
        payload = _load_resume(
            Path(resume_checkpoint),
            config=resolved,
            feature_info=feature_info,
            num_clusters=int(num_clusters),
        )
        resume_epoch = int(payload["epoch"])
        if target_epoch < resume_epoch:
            raise ValueError(
                f"target epoch {target_epoch} is before saved epoch {resume_epoch}"
            )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        initial_logits = payload["initial_logits"].detach().cpu().clone()
        best_logits = payload["best_logits"].detach().cpu().clone()
        best_epoch, best_val = int(payload["best_epoch"]), float(
            payload["best_val_proxy"]
        )
        best_temperature = float(payload["best_temperature"])
        history = [dict(row) for row in payload["history"]]
        start_epoch = resume_epoch + 1
        _restore_rng_state(payload["rng_state"])
        resumed = True
    else:
        temperature = _temperature(resolved["training"], 0)
        with torch.no_grad():
            total, components = _components(
                model, feature_package, feature_info["splits"], resolved, temperature
            )
            assignment = model(temperature)
            val_proxy = _projection_mse(
                feature_package, feature_info["splits"]["validation"], assignment
            )
        history.append(_history_row(0, temperature, total, components, val_proxy))
        best_val = val_proxy

    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, target_epoch + 1):
        temperature = _temperature(resolved["training"], epoch)
        total, _ = _components(
            model, feature_package, feature_info["splits"], resolved, temperature
        )
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(resolved["training"]["gradient_clip"])
        )
        optimizer.step()
        with torch.no_grad():
            evaluated_total, components = _components(
                model, feature_package, feature_info["splits"], resolved, temperature
            )
            assignment = model(temperature)
            val_proxy = _projection_mse(
                feature_package, feature_info["splits"]["validation"], assignment
            )
        history.append(
            _history_row(epoch, temperature, evaluated_total, components, val_proxy)
        )
        if val_proxy < best_val:
            best_val, best_epoch, best_temperature = val_proxy, epoch, temperature
            best_logits = model.assignment.logits.detach().cpu().clone()
        last_epoch = epoch

    last_logits = model.assignment.logits.detach().cpu().clone()
    continuation_rng = _capture_rng_state()
    continuation_schedule = _schedule_state(resolved["training"], last_epoch)
    model.assignment.logits.data.copy_(best_logits)
    with torch.no_grad():
        soft_raw = model(best_temperature).detach().cpu()
        selected_total, selected_components = _components(
            model, feature_package, feature_info["splits"], resolved, best_temperature
        )
    soft_downstream, hard, labels, health = finalize_assignment(soft_raw)
    soft_repaired = soft_downstream.clone()  # compatibility alias; never repaired
    test_projection = _projection_mse(
        feature_package, feature_info["splits"]["test"], soft_raw
    )
    losses = {
        "weighted_total": float(selected_total.detach().cpu()),
        **{
            name: float(value.detach().cpu())
            for name, value in selected_components.items()
        },
    }
    diagnostics = {
        "selected_epoch": int(best_epoch),
        "selection_source": "validation_only",
        "selection_metric": "val_projection_mse",
        "best_val_proxy": float(best_val),
        "test_projection_mse": float(test_projection),
        "test_evaluated_after_selection": True,
        "test_used_for_selection": False,
        "supervised_label_usage": "none",
        "initialization": init_provenance,
        "logit_update_l2": float(
            torch.linalg.vector_norm(last_logits - initial_logits)
        ),
        "resumed": resumed,
        "resume_epoch": int(resume_epoch),
        "completed_epoch": int(last_epoch),
        "total_horizon": horizon,
        "feature_package_sha256": feature_info["feature_package_sha256"],
        "assignment_health": health,
    }

    destination = None if output_dir is None else Path(output_dir)
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
        np.save(destination / "S_soft_raw.npy", soft_raw.numpy().astype(np.float32))
        np.save(
            destination / "S_soft_repaired.npy",
            soft_repaired.numpy().astype(np.float32),
        )
        np.save(destination / "S_hard.npy", hard.numpy().astype(np.float32))
        np.save(destination / "labels.npy", labels.numpy().astype(np.int64))
        _write_json(destination / "resolved_config.json", resolved)
        _write_json(
            destination / "metrics_unsup.json",
            {"losses": losses, "diagnostics": diagnostics},
        )
        _write_history(destination / "training_history.csv", history)
        _write_json(
            destination / "metadata.json",
            {
                "schema_version": 2,
                "assignment_source": "differentiable",
                "raw_soft_assignment": "S_soft_raw.npy",
                "downstream_soft_assignment": "S_soft_raw.npy",
                "repaired_soft_compatibility_alias": "S_soft_repaired.npy",
                "repair_policy": "disabled_fail_on_empty_cluster",
                "hard_assignment": "S_hard.npy",
                "source_provenance": feature_info["source_provenance"],
                "immediate_input_manifest": feature_info["immediate_input_manifest"],
                "feature_package_sha256": feature_info["feature_package_sha256"],
                "resolved_config": resolved,
                "resolved_config_sha256": _canonical_hash(resolved),
                "initialization_provenance": init_provenance,
                "software_versions": _software_versions(),
                "selection": {
                    "source": "validation_only",
                    "metric": "val_projection_mse",
                    "selected_epoch": int(best_epoch),
                    "value": float(best_val),
                },
                "test": {
                    "source": "test_only_after_selection",
                    "metric": "projection_mse",
                    "value": float(test_projection),
                    "assignment_representation": "S_soft_raw.npy",
                },
                "supervised_metrics_role": "posthoc_only",
            },
        )
        torch.save(
            _resume_payload(
                epoch=last_epoch,
                last_logits=last_logits,
                optimizer=optimizer,
                rng_state=continuation_rng,
                schedule_state=continuation_schedule,
                initial_logits=initial_logits,
                best_logits=best_logits,
                best_epoch=best_epoch,
                best_val=best_val,
                best_temperature=best_temperature,
                history=history,
                config=resolved,
                feature_info=feature_info,
                num_clusters=int(num_clusters),
            ),
            destination / "assignment_last.pt",
        )
        torch.save(
            _inference_payload(
                best_logits=best_logits,
                best_epoch=best_epoch,
                best_val=best_val,
                best_temperature=best_temperature,
                config=resolved,
                feature_info=feature_info,
                num_clusters=int(num_clusters),
            ),
            destination / "assignment_best.pt",
        )
        _write_artifact_manifest(destination)

    return DifferentiableResult(
        S_soft_raw=soft_raw,
        S_soft_repaired=soft_repaired,
        S_hard=hard,
        labels=labels,
        losses=losses,
        diagnostics=diagnostics,
        history=history,
    )


__all__ = ["MAIN_WEIGHTS", "train_assignment", "validate_training_config"]
