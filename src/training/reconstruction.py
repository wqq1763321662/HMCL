"""Two-stage training, validation selection, checkpointing, and inverse exports."""

from __future__ import annotations

import copy
import csv
from utils import sha256_file as _file_sha256
import hashlib
import json
import random
import ast
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch
from torch.nn import functional as F

from model import InverseOutput, ResidualHierarchyModel
from module import project_residual
from utils import normalize_projection_mode, probability_logit


CONFIG_FIELDS = {
    "schema_version",
    "behavior_mode",
    "stage",
    "projection_mode",
    "feedback",
    "seed",
    "probability_eps",
    "projection_eps",
    "training",
    "loss_weights",
    "selection",
    "data_protocol",
}
CHECKPOINT_FORMAT = "hbcl.inverse.checkpoint.v2"
PARENT_CHECKPOINT_FORMAT = "hbcl.inverse.parent.v1"
FORMAL_REPORTED_LOSS_WEIGHTS = {
    "graph_raw": 1.0,
    "graph_standardized": 0.05,
    "residual_distill": 0.25,
    "residual_l2": 1e-4,
    "macro_leak": 1.0,
    "prediction": 1.0,
    "hierarchy_prediction": 0.10,
    "coarse": 0.25,
    "temporal_f": 0.02,
}


def seed_everything(seed: int) -> None:
    """Seed every RNG before constructing a reported-experiment model."""

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _parent_prefixes(kind: str) -> tuple[str, ...]:
    if kind == "base_parent":
        return ("node_recurrent", "node_predictor", "initial_node_hidden")
    if kind == "hierarchy_parent":
        return (
            "hierarchy_encoder",
            "hierarchy_head",
            "hierarchy_predictor",
            "initial_hierarchy_hidden",
            "initial_flow_logits",
        )
    raise ValueError(f"unsupported parent checkpoint kind: {kind}")


def _load_strict_parent(
    model: ResidualHierarchyModel,
    path: str | Path,
    expected_sha256: str,
    kind: str,
) -> dict[str, Any]:
    source = Path(path)
    actual_sha256 = _file_sha256(source)
    if actual_sha256 != str(expected_sha256).lower():
        raise ValueError(f"{kind} SHA256 mismatch")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if (
        payload.get("format_version") != PARENT_CHECKPOINT_FORMAT
        or payload.get("checkpoint_kind") != kind
        or not isinstance(payload.get("model_state_dict"), Mapping)
    ):
        raise ValueError(f"{kind} checkpoint schema mismatch")
    prefixes = _parent_prefixes(kind)
    current = model.state_dict()
    expected = {
        name
        for name in current
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)
    }
    supplied = set(payload["model_state_dict"])
    missing, unexpected = sorted(expected - supplied), sorted(supplied - expected)
    if missing or unexpected:
        raise ValueError(
            f"{kind} strict state mismatch; missing={missing}, unexpected={unexpected}"
        )
    merged = dict(current)
    merged.update(payload["model_state_dict"])
    model.load_state_dict(merged, strict=True)
    return {
        "checkpoint_kind": kind,
        "format_version": PARENT_CHECKPOINT_FORMAT,
        "sha256": actual_sha256,
        "source_path": str(source.resolve()),
        "state_keys": sorted(supplied),
    }


def initialize_reported_model(
    model_factory: Callable[[], ResidualHierarchyModel],
    *,
    seed: int,
    base_checkpoint: str | Path,
    base_sha256: str,
    hierarchy_checkpoint: str | Path,
    hierarchy_sha256: str,
) -> ResidualHierarchyModel:
    """Seed, construct, and strictly bind both formal parent checkpoints."""

    seed_everything(seed)
    model = model_factory()
    records = {
        "base_parent": _load_strict_parent(
            model, base_checkpoint, base_sha256, "base_parent"
        ),
        "hierarchy_parent": _load_strict_parent(
            model, hierarchy_checkpoint, hierarchy_sha256, "hierarchy_parent"
        ),
    }
    model.reported_parent_checkpoints = records
    return model


def load_stage1_handoff(
    model: ResidualHierarchyModel,
    checkpoint: str | Path,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    """Load a residual inference-best checkpoint as the explicit joint parent."""

    source = Path(checkpoint)
    actual_sha256 = _file_sha256(source)
    if actual_sha256 != str(expected_sha256).lower():
        raise ValueError("stage-1 inference-best SHA256 mismatch")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if (
        payload.get("format_version") != CHECKPOINT_FORMAT
        or payload.get("checkpoint_kind") != "inference_best"
        or payload.get("stage") != "residual"
        or payload.get("behavior_mode") != "reported_experiment"
        or not isinstance(payload.get("model_state_dict"), Mapping)
    ):
        raise ValueError("stage-1 handoff must be a reported residual inference_best")
    current_parents = getattr(model, "reported_parent_checkpoints", None)
    saved_parents = payload.get("parent_checkpoints")
    if not isinstance(current_parents, Mapping) or not isinstance(
        saved_parents, Mapping
    ):
        raise ValueError("stage-1 handoff has no bound parent checkpoints")
    for kind in ("base_parent", "hierarchy_parent"):
        if (
            kind not in current_parents
            or kind not in saved_parents
            or current_parents[kind].get("sha256") != saved_parents[kind].get("sha256")
        ):
            raise ValueError(f"stage-1 parent mismatch for {kind}")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    record = {
        "checkpoint_kind": "inference_best",
        "format_version": CHECKPOINT_FORMAT,
        "sha256": actual_sha256,
        "source_path": str(source.resolve()),
        "stage": "residual",
    }
    model.stage1_handoff = record
    return record


def _json_ready(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_ready(payload), indent=2, sort_keys=True), encoding="utf-8"
    )


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_json_ready(value), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _exact(value: Mapping[str, Any], expected: set[str], path: str) -> None:
    missing, unknown = sorted(expected - set(value)), sorted(set(value) - expected)
    if missing:
        raise ValueError(f"{path} missing field(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"unknown {path} field(s): {', '.join(unknown)}")


def tensor_content_record(value: torch.Tensor) -> dict[str, Any]:
    """Canonical content binding used for in-memory assignment/data tensors."""

    array = torch.as_tensor(value).detach().cpu().contiguous().numpy()
    header = json.dumps(
        {"dtype": str(array.dtype), "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "content_sha256": hashlib.sha256(header + b"\0" + array.tobytes()).hexdigest(),
        "dtype": str(array.dtype),
        "shape": list(array.shape),
    }


def _identity_values(
    value: Any, *, size: int, path: str, required: bool
) -> list[str | None]:
    if value is None:
        if required:
            raise ValueError(f"{path} is required for validated_files")
        return [None] * size
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{path} must contain one identity per sample")
    result: list[str | None] = []
    for item in value:
        if item is None and not required:
            result.append(None)
        elif not isinstance(item, str) or not item.strip():
            raise ValueError(f"{path} must contain non-empty strings")
        else:
            result.append(item.strip())
    return result


def runtime_loader_bindings(
    loaders: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    source_type: str = "in_memory",
) -> dict[str, dict[str, Any]]:
    """Hash every sample tensor and identity without advancing loader RNG state.

    The combined sample hash deliberately excludes the claimed identity.  A sample
    therefore cannot be moved to another split merely by changing its sample/group
    label.
    """

    if source_type not in {"validated_files", "in_memory"}:
        raise ValueError("runtime binding source_type is unsupported")
    if set(loaders) != {"train", "validation", "test"}:
        raise ValueError("loaders must contain train/validation/test")
    global_rng = _capture_rng_state()
    loader_rng = _capture_loader_rng(loaders)
    try:
        result: dict[str, dict[str, Any]] = {}
        owners = {"sample_id": {}, "group_id": {}, "content_sha256": {}}
        for split in ("train", "validation", "test"):
            samples: list[dict[str, Any]] = []
            offset = 0
            for batch in loaders[split]:
                if not isinstance(batch, Mapping):
                    raise ValueError(f"{split} loader batches must be mappings")
                tensors = {
                    str(name): value
                    for name, value in batch.items()
                    if name not in {"sample_ids", "group_ids"}
                }
                if not tensors or any(
                    not isinstance(value, torch.Tensor) for value in tensors.values()
                ):
                    raise ValueError(f"{split} sample fields must be tensors")
                sizes = {
                    int(value.shape[0]) for value in tensors.values() if value.ndim > 0
                }
                if len(sizes) != 1 or any(
                    value.ndim == 0 for value in tensors.values()
                ):
                    raise ValueError(f"{split} tensor batch dimensions must agree")
                size = sizes.pop()
                sample_ids = _identity_values(
                    batch.get("sample_ids"),
                    size=size,
                    path=f"{split}.sample_ids",
                    required=source_type == "validated_files",
                )
                group_ids = _identity_values(
                    batch.get("group_ids"),
                    size=size,
                    path=f"{split}.group_ids",
                    required=source_type == "validated_files",
                )
                for index in range(size):
                    tensor_records = {
                        name: tensor_content_record(value[index])
                        for name, value in sorted(tensors.items())
                    }
                    sample_id = sample_ids[index] or f"{split}:{offset + index:08d}"
                    record = {
                        "sample_id": sample_id,
                        "group_id": group_ids[index],
                        "content_sha256": _hash(tensor_records),
                        "tensors": tensor_records,
                    }
                    for key in ("sample_id", "group_id", "content_sha256"):
                        identity = record[key]
                        if identity is None:
                            continue
                        previous = owners[key].get(identity)
                        if previous is not None and previous != split:
                            label = "sample content" if key == "content_sha256" else key
                            raise ValueError(
                                f"{label} appears in multiple splits: {previous}, {split}"
                            )
                        owners[key][identity] = split
                    samples.append(record)
                offset += size
            if not samples:
                raise ValueError(f"{split} loader must not be empty")
            tensor_names = set(samples[0]["tensors"])
            if any(set(sample["tensors"]) != tensor_names for sample in samples):
                raise ValueError(f"{split} tensor schema changes between samples")
            membership = [
                {"sample_id": sample["sample_id"], "group_id": sample["group_id"]}
                for sample in samples
            ]
            result[split] = {
                "samples": samples,
                "array_content_sha256": {
                    name: _hash(
                        [
                            sample["tensors"][name]["content_sha256"]
                            for sample in samples
                        ]
                    )
                    for name in sorted(tensor_names)
                },
                "membership_sha256": _hash(membership),
            }
        return result
    finally:
        _restore_rng_state(global_rng)
        _restore_loader_rng(loaders, loader_rng)


def validate_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    _exact(
        config, CONFIG_FIELDS | ({"model"} if "model" in config else set()), "config"
    )
    value = copy.deepcopy(dict(config))
    if value["schema_version"] != 2 or value["behavior_mode"] not in {
        "reported_experiment",
        "paper_equation",
        "release_variant",
    }:
        raise ValueError("config schema_version/behavior_mode is unsupported")
    if value["stage"] not in {"residual", "joint"}:
        raise ValueError("config.stage must be residual or joint")
    value["projection_mode"] = normalize_projection_mode(value["projection_mode"])[0]
    if (
        not isinstance(value["feedback"], bool)
        or not isinstance(value["seed"], int)
        or value["seed"] < 0
    ):
        raise ValueError("feedback/seed are invalid")
    value["probability_eps"] = float(value["probability_eps"])
    value["projection_eps"] = float(value["projection_eps"])
    if not (0.0 < value["probability_eps"] < 0.5) or value["projection_eps"] <= 0.0:
        raise ValueError("probability_eps/projection_eps are invalid")
    if value["behavior_mode"] in {"reported_experiment", "paper_equation"}:
        if value["probability_eps"] != 1e-4:
            raise ValueError(
                "reported probability_eps must equal formal new3 value 1e-4"
            )
        if value["projection_eps"] != 1e-5:
            raise ValueError(
                "reported projection_eps must equal formal new3 value 1e-5"
            )
    training = value["training"]
    _exact(
        training,
        {
            "total_epochs",
            "stop_after_epoch",
            "checkpoint_every",
            "lr",
            "lr_end_factor",
            "weight_decay",
            "grad_clip",
        },
        "config.training",
    )
    if not isinstance(training["total_epochs"], int) or training["total_epochs"] < 1:
        raise ValueError("src.training.total_epochs must be positive")
    stop = training["stop_after_epoch"]
    if stop is not None and (
        not isinstance(stop, int) or stop < 1 or stop > training["total_epochs"]
    ):
        raise ValueError(
            "src.training.stop_after_epoch must lie within the immutable horizon"
        )
    if (
        not isinstance(training["checkpoint_every"], int)
        or training["checkpoint_every"] < 1
    ):
        raise ValueError("src.training.checkpoint_every must be positive")
    if (
        float(training["lr"]) <= 0
        or not 0.0 < float(training["lr_end_factor"]) <= 1.0
        or float(training["weight_decay"]) < 0
        or float(training["grad_clip"]) <= 0
    ):
        raise ValueError("training optimizer values are invalid")
    weights = value["loss_weights"]
    _exact(weights, set(FORMAL_REPORTED_LOSS_WEIGHTS), "config.loss_weights")
    value["loss_weights"] = {name: float(weights[name]) for name in weights}
    if any(
        not np.isfinite(item) or item < 0 for item in value["loss_weights"].values()
    ):
        raise ValueError("loss weights must be finite and nonnegative")
    if (
        value["behavior_mode"] in {"reported_experiment", "paper_equation"}
        and value["loss_weights"] != FORMAL_REPORTED_LOSS_WEIGHTS
    ):
        raise ValueError(
            "reported loss_weights must match the formal new3 nine-term objective"
        )
    if value["selection"] != {"source": "validation_only", "metric": "loss"}:
        raise ValueError("selection must be validation_only:loss")
    if value["data_protocol"] not in {
        "group_mean_mechanism_pretraining",
        "subject_split",
    }:
        raise ValueError("data_protocol is unsupported")
    if (
        value["stage"] == "residual"
        and value["data_protocol"] != "group_mean_mechanism_pretraining"
    ):
        raise ValueError("residual stage requires group_mean_mechanism_pretraining")
    if value["stage"] == "joint" and value["data_protocol"] != "subject_split":
        raise ValueError("joint stage requires subject_split")
    return value


def _require_sha256(value: Any, path: str) -> str:
    text = str(value).lower()
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ValueError(f"{path} SHA256 is invalid")
    return text


def _runtime_summaries(
    splits: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, Any], dict[str, str]]:
    arrays = {
        split: copy.deepcopy(record["array_content_sha256"])
        for split, record in splits.items()
    }
    memberships = {
        split: str(record["membership_sha256"]) for split, record in splits.items()
    }
    return arrays, memberships


def _canonical_chunk_records(value: Any) -> list[dict[str, Any]]:
    fields = {
        "sample_index",
        "sample_id",
        "group_id",
        "split",
        "source_interval",
        "reset_id",
        "reset_segment",
    }
    if not isinstance(value, list) or not value:
        raise ValueError("validated canonical chunk records must be a non-empty list")
    records: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"chunk_records[{index}] must be a mapping")
        _exact(item, fields, f"chunk_records[{index}]")
        sample_index = item["sample_index"]
        if (
            not isinstance(sample_index, int)
            or isinstance(sample_index, bool)
            or sample_index < 0
        ):
            raise ValueError(f"chunk_records[{index}].sample_index is invalid")
        for name in ("sample_id", "group_id", "reset_id"):
            if not isinstance(item[name], str) or not item[name].strip():
                raise ValueError(f"chunk_records[{index}].{name} is invalid")
        if item["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"chunk_records[{index}].split is invalid")
        intervals: dict[str, list[int]] = {}
        for name in ("source_interval", "reset_segment"):
            interval = item[name]
            if (
                not isinstance(interval, list)
                or len(interval) != 2
                or any(
                    not isinstance(point, int) or isinstance(point, bool)
                    for point in interval
                )
                or interval[0] < 0
                or interval[0] >= interval[1]
            ):
                raise ValueError(f"chunk_records[{index}].{name} is invalid")
            intervals[name] = [int(interval[0]), int(interval[1])]
        if not (
            intervals["reset_segment"][0] <= intervals["source_interval"][0]
            and intervals["source_interval"][1] <= intervals["reset_segment"][1]
        ):
            raise ValueError(f"chunk_records[{index}] crosses its reset segment")
        records.append(
            {
                "sample_index": sample_index,
                "sample_id": item["sample_id"].strip(),
                "group_id": item["group_id"].strip(),
                "split": item["split"],
                "source_interval": intervals["source_interval"],
                "reset_id": item["reset_id"].strip(),
                "reset_segment": intervals["reset_segment"],
            }
        )
    records.sort(
        key=lambda item: (
            item["sample_index"],
            item["sample_id"],
            item["group_id"],
            item["split"],
            item["source_interval"],
            item["reset_id"],
            item["reset_segment"],
        )
    )
    if [item["sample_index"] for item in records] != list(range(len(records))):
        raise ValueError(
            "canonical chunk records require unique contiguous sample_index values"
        )
    return records


def _validate_provenance(
    provenance: Mapping[str, Any] | None,
    model: ResidualHierarchyModel,
    config: Mapping[str, Any],
    loaders: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, Any]:
    actual_assignment = tensor_content_record(model.assignment)
    if provenance is None:
        actual_splits = runtime_loader_bindings(loaders, source_type="in_memory")
        arrays, memberships = _runtime_summaries(actual_splits)
        bound: dict[str, Any] = {
            "schema_version": 2,
            "source_type": "in_memory",
            "assignment_manifest": {
                "schema_version": 2,
                "source_type": "in_memory",
                "assignment_source": "in_memory",
                "tensor_content_sha256": actual_assignment["content_sha256"],
                "dtype": actual_assignment["dtype"],
                "shape": actual_assignment["shape"],
            },
            "teacher_manifest": {
                "schema_version": 2,
                "source_type": "in_memory",
                "split_policy": "runtime_sample_split",
                "chunk_policy": "not_declared",
                "split_array_content_sha256": arrays,
                "split_membership_sha256": memberships,
            },
            "projection_manifest": {
                "schema_version": 2,
                "source_type": "in_memory",
                "assignment_tensor_content_sha256": actual_assignment["content_sha256"],
                "projection_mode": config["projection_mode"],
                "eps": float(config["projection_eps"]),
            },
            "validated_input_manifest": None,
            "runtime_bindings": {
                "schema_version": 2,
                "source_type": "in_memory",
                "assignment": actual_assignment,
                "splits": actual_splits,
            },
        }
    else:
        if not isinstance(provenance, Mapping):
            raise ValueError("provenance must be a mapping or None")
        _exact(
            provenance,
            {
                "schema_version",
                "source_type",
                "assignment_manifest",
                "teacher_manifest",
                "projection_manifest",
                "validated_input_manifest",
                "runtime_bindings",
            },
            "provenance",
        )
        if (
            provenance["schema_version"] != 2
            or provenance["source_type"] != "validated_files"
        ):
            raise ValueError(
                "supplied provenance must use validated_files schema_version 2"
            )
        assignment = provenance["assignment_manifest"]
        teacher = provenance["teacher_manifest"]
        projection = provenance["projection_manifest"]
        _exact(
            assignment,
            {
                "schema_version",
                "source_type",
                "assignment_source",
                "manifest_sha256",
                "tensor_file_sha256",
                "tensor_content_sha256",
                "dtype",
                "shape",
            },
            "assignment_manifest",
        )
        _exact(
            teacher,
            {
                "schema_version",
                "source_type",
                "manifest_sha256",
                "split_policy",
                "chunk_policy",
                "split_array_content_sha256",
                "split_membership_sha256",
                "chunk_records_sha256",
            },
            "teacher_manifest",
        )
        _exact(
            projection,
            {
                "schema_version",
                "source_type",
                "assignment_tensor_content_sha256",
                "projection_mode",
                "eps",
            },
            "projection_manifest",
        )
        for name, record in (
            ("assignment", assignment),
            ("teacher", teacher),
            ("projection", projection),
        ):
            if (
                record["schema_version"] != 2
                or record["source_type"] != "validated_files"
            ):
                raise ValueError(f"{name} provenance source/schema mismatch")
        if assignment["assignment_source"] not in {
            "fixed_atlas",
            "cluster",
            "differentiable",
        }:
            raise ValueError("assignment_source is unsupported")
        if assignment["dtype"] != "float32" or assignment["shape"] != [
            model.num_nodes,
            model.num_regions,
        ]:
            raise ValueError("assignment manifest dtype/shape mismatch")
        for path in ("manifest_sha256", "tensor_file_sha256", "tensor_content_sha256"):
            _require_sha256(assignment[path], f"assignment_manifest.{path}")
        for path in ("manifest_sha256", "chunk_records_sha256"):
            _require_sha256(teacher[path], f"teacher_manifest.{path}")
        _require_sha256(
            projection["assignment_tensor_content_sha256"],
            "projection_manifest.assignment_tensor_content_sha256",
        )
        mode = normalize_projection_mode(projection["projection_mode"])[0]
        if mode != config["projection_mode"] or mode != model.projection_mode:
            raise ValueError("projection mode provenance mismatch")
        if float(projection["eps"]) != float(config["projection_eps"]):
            raise ValueError("projection epsilon provenance mismatch")
        if (
            teacher["split_policy"] != "explicit_train_validation_test"
            or teacher["chunk_policy"] != "reset_safe_no_crossing"
        ):
            raise ValueError("teacher split/chunk provenance is unsupported")
        validated = provenance["validated_input_manifest"]
        if not isinstance(validated, Mapping):
            raise ValueError("validated_input_manifest must be a mapping")
        _exact(
            validated,
            {
                "schema_version",
                "artifact_type",
                "data",
                "assignment",
                "config",
                "arrays",
                "derived",
            },
            "validated_input_manifest",
        )
        if (
            validated["schema_version"] != 1
            or validated["artifact_type"] != "hbcl.inverse.validated_input.v1"
        ):
            raise ValueError("validated input schema is unsupported")
        derived = validated["derived"]
        if not isinstance(derived, Mapping):
            raise ValueError("validated_input_manifest.derived must be a mapping")
        grouping_key = derived.get("grouping_key")
        split_groups = derived.get("split_group_ids")
        if (
            not isinstance(grouping_key, str)
            or not grouping_key.strip()
            or not isinstance(split_groups, Mapping)
        ):
            raise ValueError("validated grouping evidence is missing")
        if set(split_groups) != {"train", "validation", "test"}:
            raise ValueError("split_group_ids must contain train/validation/test")
        group_sets = {name: set(split_groups[name]) for name in split_groups}
        if config["data_protocol"] == "subject_split" and (
            not all(group_sets.values())
            or group_sets["train"] & group_sets["validation"]
            or group_sets["train"] & group_sets["test"]
            or group_sets["validation"] & group_sets["test"]
        ):
            raise ValueError(
                "subject_split requires disjoint non-empty subject/group IDs"
            )
        runtime = provenance["runtime_bindings"]
        if not isinstance(runtime, Mapping):
            raise ValueError("runtime_bindings must be a mapping")
        _exact(
            runtime,
            {"schema_version", "source_type", "assignment", "splits"},
            "runtime_bindings",
        )
        if (
            runtime["schema_version"] != 2
            or runtime["source_type"] != "validated_files"
        ):
            raise ValueError("runtime binding source/schema mismatch")
        if runtime["assignment"] != actual_assignment:
            raise ValueError("runtime assignment content binding mismatch")
        actual_splits = runtime_loader_bindings(loaders, source_type="validated_files")
        if runtime["splits"] != actual_splits:
            raise ValueError("runtime split sample/content binding mismatch")
        arrays, memberships = _runtime_summaries(actual_splits)
        if teacher["split_array_content_sha256"] != arrays:
            raise ValueError("teacher split array content binding mismatch")
        if teacher["split_membership_sha256"] != memberships:
            raise ValueError("teacher split membership binding mismatch")
        if assignment["tensor_content_sha256"] != actual_assignment["content_sha256"]:
            raise ValueError("assignment tensor_content_sha256 mismatch")
        if (
            projection["assignment_tensor_content_sha256"]
            != actual_assignment["content_sha256"]
        ):
            raise ValueError("projection assignment content binding mismatch")
        if assignment["manifest_sha256"] != validated["assignment"].get("sha256"):
            raise ValueError("assignment manifest file binding mismatch")
        nested_assignment = validated["assignment"].get("manifest")
        if not isinstance(nested_assignment, Mapping) or assignment[
            "tensor_file_sha256"
        ] != nested_assignment.get("sha256"):
            raise ValueError("assignment tensor file binding mismatch")
        if teacher["manifest_sha256"] != validated["data"].get("sha256"):
            raise ValueError("teacher manifest file binding mismatch")
        if derived.get("split_array_content_sha256") != arrays:
            raise ValueError("validated split array content binding mismatch")
        if derived.get("split_membership_sha256") != memberships:
            raise ValueError("validated split membership binding mismatch")
        chunk_records = derived.get("chunk_records")
        canonical_chunks = _canonical_chunk_records(chunk_records)
        actual_chunk_sha256 = _hash(canonical_chunks)
        if teacher["chunk_records_sha256"] != actual_chunk_sha256:
            raise ValueError("teacher canonical chunk records SHA256 mismatch")
        if derived.get("chunk_records_sha256") != actual_chunk_sha256:
            raise ValueError("validated canonical chunk records SHA256 mismatch")
        actual_membership = sorted(
            (split, sample["sample_id"], sample["group_id"])
            for split, split_record in actual_splits.items()
            for sample in split_record["samples"]
        )
        chunk_membership = sorted(
            (record.get("split"), record.get("sample_id"), record.get("group_id"))
            for record in canonical_chunks
            if isinstance(record, Mapping)
        )
        if chunk_membership != actual_membership:
            raise ValueError("chunk membership does not match runtime samples")
        bound = copy.deepcopy(dict(provenance))
    bound["parent_checkpoints"] = copy.deepcopy(
        getattr(model, "reported_parent_checkpoints", {})
    )
    bound["parent_checkpoint_manifests"] = copy.deepcopy(
        getattr(model, "reported_parent_manifests", {})
    )
    bound["stage1_handoff"] = copy.deepcopy(getattr(model, "stage1_handoff", None))
    bound["stage1_handoff_manifest"] = copy.deepcopy(
        getattr(model, "stage1_handoff_manifest", None)
    )
    bound["software_versions"] = {
        "python": ".".join(map(str, __import__("sys").version_info[:3])),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }
    return bound


def set_trainable_stage(
    model: ResidualHierarchyModel, stage: str
) -> dict[str, list[str]]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if stage == "residual":
        for parameter in model.residual.parameters():
            parameter.requires_grad_(True)
    elif stage == "joint":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    else:
        raise ValueError("stage must be residual or joint")
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    frozen = [
        name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    ]
    return {
        "stage": stage,
        "trainable": trainable,
        "frozen": frozen,
        "assignment": "fixed_buffer",
    }


def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    nodes = matrix.shape[-1]
    mask = ~torch.eye(nodes, dtype=torch.bool, device=matrix.device)
    return matrix[..., mask]


def _correlation_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = _off_diagonal(prediction).flatten(0, -2)
    target = _off_diagonal(target).flatten(0, -2)
    prediction = F.normalize(
        prediction - prediction.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6
    )
    target = F.normalize(target - target.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
    return (1.0 - (prediction * target).sum(dim=-1)).mean()


def _coarsen(graph: torch.Tensor, assignment: torch.Tensor) -> torch.Tensor:
    occupancy = assignment.sum(dim=0).clamp_min(1e-6)
    result = torch.einsum("nk,btnm,ml->btkl", assignment, graph, assignment)
    return result / (occupancy[:, None] * occupancy[None, :])[None, None]


def hierarchy_objective(
    output: InverseOutput,
    batch: Mapping[str, torch.Tensor],
    config: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The complete nine-term objective used by the formal new3 path."""

    teacher = batch["teacher_graph"].to(output.inverse_graph_raw)
    target = batch["target"].to(output.predictions)
    graph_raw = F.mse_loss(output.inverse_graph_raw, teacher)
    graph_standardized = _correlation_loss(output.inverse_graph_raw, teacher)
    base_logits = probability_logit(
        output.block_graph, eps=float(config["probability_eps"])
    )
    teacher_delta = (
        probability_logit(teacher, eps=float(config["probability_eps"])) - base_logits
    )
    batch_size, length, nodes, _ = teacher_delta.shape
    expected_residual = (
        project_residual(
            teacher_delta.reshape(batch_size * length, nodes, nodes),
            output.aux["assignment"],
            config["projection_mode"],
            eps=float(config["projection_eps"]),
        )
        .reshape_as(teacher_delta)
        .detach()
    )
    residual_effect = output.aux["residual_effect"]
    residual_distill = F.mse_loss(residual_effect, expected_residual)
    residual_l2 = residual_effect.square().mean()
    macro_leak = output.aux["macro_leak"]
    hierarchy_prediction = F.mse_loss(output.aux["hierarchy_prediction"], target)
    prediction = (
        F.mse_loss(output.aux["node_prediction"], target)
        if "node_prediction" in output.aux
        else output.inverse_graph_raw.new_zeros(())
    )
    coarse_target = _coarsen(teacher, output.aux["assignment"]).detach()
    coarse = F.mse_loss(output.aux["f_probability"], coarse_target)
    flow = output.aux["f_probability"]
    temporal_f = (
        (flow[:, 1:] - flow[:, :-1]).square().mean()
        if flow.shape[1] > 1
        else output.inverse_graph_raw.new_zeros(())
    )
    weights = config["loss_weights"]
    total = (
        weights["graph_raw"] * graph_raw
        + weights["graph_standardized"] * graph_standardized
        + weights["residual_distill"] * residual_distill
        + weights["residual_l2"] * residual_l2
        + weights["macro_leak"] * macro_leak
        + weights["prediction"] * prediction
        + weights["hierarchy_prediction"] * hierarchy_prediction
        + weights["coarse"] * coarse
        + weights["temporal_f"] * temporal_f
    )
    components = {
        "loss": total,
        "graph_raw": graph_raw,
        "graph_standardized": graph_standardized,
        "graph_correlation": 1.0 - graph_standardized,
        "residual_distill": residual_distill,
        "residual_l2": residual_l2,
        "macro_leak": macro_leak,
        "left_leak": output.aux["left_leak"],
        "right_leak": output.aux["right_leak"],
        "prediction": prediction,
        "hierarchy_prediction": hierarchy_prediction,
        "coarse": coarse,
        "temporal_f": temporal_f,
        "residual_gate": output.aux["residual_gate"],
        "feedback_gate": output.aux["feedback_gate"],
        "theta_mean": output.aux.get(
            "theta", output.inverse_graph_raw.new_zeros(())
        ).mean(),
    }
    return total, components


def _loss(
    output: InverseOutput, batch: Mapping[str, torch.Tensor], config: Mapping[str, Any]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return hierarchy_objective(output, batch, config)


def _move(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: value.to("cpu") if isinstance(value, torch.Tensor) else value
        for name, value in batch.items()
    }


def _epoch(
    model: ResidualHierarchyModel,
    loader: Iterable[Mapping[str, torch.Tensor]],
    config: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    model.train(optimizer is not None)
    totals: dict[str, float] = {}
    count = 0
    for source in loader:
        batch = _move(source)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            output = model(batch, feedback=bool(config["feedback"]))
            total, components = _loss(output, batch, config)
            if optimizer is not None:
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    float(config["training"]["grad_clip"]),
                )
                optimizer.step()
        batch_size = int(batch["teacher_graph"].shape[0])
        for name, value in components.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
        count += batch_size
    if count == 0:
        raise ValueError("loader must contain at least one batch")
    return {name: value / count for name, value in totals.items()}


@torch.no_grad()
def _collect(
    model: ResidualHierarchyModel,
    loader: Iterable[Mapping[str, torch.Tensor]],
    feedback: bool,
) -> tuple[InverseOutput, dict[str, torch.Tensor]]:
    model.eval()
    outputs, batches = [], []
    for source in loader:
        batch = _move(source)
        outputs.append(model(batch, feedback=feedback))
        batches.append(batch)
    if not outputs:
        raise ValueError("test loader must not be empty")

    def join(name: str) -> torch.Tensor:
        return torch.cat([getattr(item, name) for item in outputs], dim=0)

    combined_aux = dict(outputs[0].aux)
    for name in (
        "analysis_raw_norm",
        "recurrence_message",
        "hierarchy_prediction",
        "f_probability",
        "residual_effect",
        "node_states",
        "node_prediction",
    ):
        if all(name in item.aux for item in outputs):
            combined_aux[name] = torch.cat([item.aux[name] for item in outputs], dim=0)
    combined = InverseOutput(
        predictions=join("predictions"),
        hierarchy_flow=join("hierarchy_flow"),
        block_graph=join("block_graph"),
        residual_graph=join("residual_graph"),
        inverse_graph_raw=join("inverse_graph_raw"),
        inverse_graph_message=join("inverse_graph_message"),
        aux=combined_aux,
    )
    return combined, {
        name: torch.cat([batch[name] for batch in batches], dim=0)
        for name, value in batches[0].items()
        if isinstance(value, torch.Tensor)
    }


def _immutable_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(dict(config))
    value["training"]["stop_after_epoch"] = None
    return value


def _capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": repr(random.getstate()),
        "numpy": {
            "name": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64, copy=True)),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(ast.literal_eval(str(state["python"])))
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            str(numpy_state["name"]),
            numpy_state["keys"].cpu().numpy().astype(np.uint32, copy=False),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(list(state["torch_cuda"]))


def _loader_generators(
    loaders: Mapping[str, Iterable[Mapping[str, torch.Tensor]]]
) -> dict[str, torch.Generator]:
    result: dict[str, torch.Generator] = {}
    for split, loader in loaders.items():
        direct = getattr(loader, "generator", None)
        sampler = getattr(getattr(loader, "sampler", None), "generator", None)
        if isinstance(direct, torch.Generator):
            result[f"{split}.loader"] = direct
        if isinstance(sampler, torch.Generator):
            result[f"{split}.sampler"] = sampler
    return result


def _capture_loader_rng(
    loaders: Mapping[str, Iterable[Mapping[str, torch.Tensor]]]
) -> dict[str, torch.Tensor]:
    return {
        name: generator.get_state()
        for name, generator in _loader_generators(loaders).items()
    }


def _restore_loader_rng(
    loaders: Mapping[str, Iterable[Mapping[str, torch.Tensor]]],
    states: Mapping[str, torch.Tensor],
) -> None:
    generators = _loader_generators(loaders)
    if set(generators) != set(states):
        raise ValueError("resume loader RNG topology mismatch")
    for name, state in states.items():
        generators[name].set_state(state.cpu())


def _write_history(destination: Path, history: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in history for key in row})
    with (destination / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def _artifact_record(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sha256": _file_sha256(path),
        "size_bytes": path.stat().st_size,
    }
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        record.update({"dtype": str(array.dtype), "shape": list(array.shape)})
    elif path.suffix == ".pt":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        record.update(
            {
                "format_version": payload.get("format_version"),
                "checkpoint_kind": payload.get("checkpoint_kind"),
                "stage": payload.get("stage"),
            }
        )
    return record


def _write_artifact_manifest(destination: Path) -> None:
    names = {
        "config.json",
        "data_manifest.json",
        "freeze_manifest.json",
        "training_history.csv",
        "summary.json",
        "validated_input_manifest.json",
        "F_t.npy",
        "block_graph.npy",
        "residual_graph.npy",
        "inverse_graph_raw.npy",
        "inverse_graph_message.npy",
        "analysis_raw_norm.npy",
        "recurrence_message.npy",
        "prediction.npy",
        "inverse_resume_state.pt",
        "inverse_inference_best.pt",
    }
    names.update(
        path.name for path in destination.glob("inverse_resume_state_epoch_*.pt")
    )
    artifacts = {
        name: _artifact_record(destination / name)
        for name in sorted(names)
        if (destination / name).is_file()
    }
    _write_json(
        destination / "artifact_manifest.json",
        {
            "schema_version": 2,
            "artifact_type": "hbcl.inverse.outputs.v2",
            "artifacts": artifacts,
        },
    )


def _resume_payload(
    *,
    model: ResidualHierarchyModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    history: list[dict[str, Any]],
    best_score: float,
    best_epoch: int,
    best_state: Mapping[str, torch.Tensor],
    immutable_config_sha256: str,
    provenance_sha256: str,
    loaders: Mapping[str, Iterable[Mapping[str, torch.Tensor]]],
    resolved: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT,
        "checkpoint_kind": "resume_state",
        "stage": resolved["stage"],
        "behavior_mode": resolved["behavior_mode"],
        "epoch": int(epoch),
        "total_epochs": int(resolved["training"]["total_epochs"]),
        "model_state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "history": copy.deepcopy(history),
        "best_validation": float(best_score),
        "best_epoch": int(best_epoch),
        "best_state_dict": {
            name: value.detach().cpu().clone() for name, value in best_state.items()
        },
        "immutable_config_sha256": immutable_config_sha256,
        "provenance_sha256": provenance_sha256,
        "rng_state": _capture_rng_state(),
        "loader_rng_state": _capture_loader_rng(loaders),
        "parent_checkpoints": copy.deepcopy(
            getattr(model, "reported_parent_checkpoints", {})
        ),
        "stage1_handoff": copy.deepcopy(getattr(model, "stage1_handoff", None)),
    }


def _train(
    model: ResidualHierarchyModel,
    loaders: Mapping[str, Iterable[Mapping[str, Any]]],
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    provenance: Mapping[str, Any] | None,
    resume_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    resolved = validate_training_config(config)
    if set(loaders) != {"train", "validation", "test"}:
        raise ValueError("loaders must contain train/validation/test")
    bound = _validate_provenance(provenance, model, resolved, loaders)
    if float(model.probability_eps) != float(resolved["probability_eps"]):
        raise ValueError("model/config probability_eps mismatch")
    if resolved["behavior_mode"] == "reported_experiment":
        if bound["source_type"] != "validated_files":
            raise ValueError("reported_experiment requires validated_files provenance")
        parents = getattr(model, "reported_parent_checkpoints", None)
        if not isinstance(parents, Mapping) or set(parents) != {
            "base_parent",
            "hierarchy_parent",
        }:
            raise ValueError(
                "reported_experiment requires bound base and hierarchy parents"
            )
        if resolved["stage"] == "joint" and not isinstance(
            getattr(model, "stage1_handoff", None), Mapping
        ):
            raise ValueError(
                "reported joint stage requires residual inference_best handoff"
            )
    seed_everything(resolved["seed"])
    freeze = set_trainable_stage(model, resolved["stage"])
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(resolved["training"]["lr"]),
        weight_decay=float(resolved["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=float(resolved["training"]["lr_end_factor"]),
        total_iters=int(resolved["training"]["total_epochs"]),
    )
    start, history, best_score, best_state, best_epoch = 1, [], float("inf"), None, 0
    provenance_hash = _hash(bound)
    immutable_config_hash = _hash(_immutable_config(resolved))
    total_epochs = int(resolved["training"]["total_epochs"])
    stop_epoch = resolved["training"]["stop_after_epoch"]
    stop_epoch = total_epochs if stop_epoch is None else int(stop_epoch)
    if resume_checkpoint is not None:
        payload = torch.load(
            Path(resume_checkpoint), map_location="cpu", weights_only=True
        )
        if (
            payload.get("format_version") != CHECKPOINT_FORMAT
            or payload.get("checkpoint_kind") != "resume_state"
        ):
            raise ValueError("only trusted inverse resume_state may resume")
        if (
            payload.get("immutable_config_sha256") != immutable_config_hash
            or payload.get("provenance_sha256") != provenance_hash
            or int(payload.get("total_epochs", -1)) != total_epochs
        ):
            raise ValueError("resume config/provenance mismatch")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        start, history = int(payload["epoch"]) + 1, list(payload["history"])
        best_score, best_state, best_epoch = (
            float(payload["best_validation"]),
            payload["best_state_dict"],
            int(payload["best_epoch"]),
        )
        if stop_epoch < start:
            raise ValueError("resume target must exceed saved epoch")
        _restore_rng_state(payload["rng_state"])
        _restore_loader_rng(loaders, payload["loader_rng_state"])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _write_json(destination / "config.json", resolved)
    _write_json(
        destination / "data_manifest.json",
        {**bound, "provenance_sha256": provenance_hash},
    )
    _write_json(destination / "freeze_manifest.json", freeze)
    for epoch in range(start, stop_epoch + 1):
        train_metrics = _epoch(model, loaders["train"], resolved, optimizer)
        with torch.no_grad():
            val_metrics = _epoch(model, loaders["validation"], resolved, None)
        history.append(
            {
                "epoch": epoch,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
        )
        if val_metrics["loss"] < best_score:
            best_score, best_epoch = val_metrics["loss"], epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        scheduler.step()
        payload = _resume_payload(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            history=history,
            best_score=best_score,
            best_epoch=best_epoch,
            best_state=best_state,
            immutable_config_sha256=immutable_config_hash,
            provenance_sha256=provenance_hash,
            loaders=loaders,
            resolved=resolved,
        )
        torch.save(payload, destination / "inverse_resume_state.pt")
        if epoch % int(resolved["training"]["checkpoint_every"]) == 0:
            torch.save(
                payload, destination / f"inverse_resume_state_epoch_{epoch:04d}.pt"
            )
        _write_history(destination, history)
    if best_state is None:
        raise ValueError("resume target must exceed saved epoch")
    if stop_epoch < total_epochs:
        summary = {
            "status": "interrupted",
            "stage": resolved["stage"],
            "completed_epoch": stop_epoch,
            "total_epochs": total_epochs,
            "resume_checkpoint": "inverse_resume_state.pt",
            "test_evaluated_after_selection": False,
        }
        _write_json(destination / "summary.json", summary)
        _write_artifact_manifest(destination)
        return summary
    last_state = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    model.load_state_dict(best_state, strict=True)
    with torch.no_grad():
        test_metrics = _epoch(model, loaders["test"], resolved, None)
    output, _ = _collect(model, loaders["test"], bool(resolved["feedback"]))
    arrays = {
        "F_t.npy": output.hierarchy_flow,
        "block_graph.npy": output.block_graph,
        "residual_graph.npy": output.residual_graph,
        "inverse_graph_raw.npy": output.inverse_graph_raw,
        "inverse_graph_message.npy": output.inverse_graph_message,
        "analysis_raw_norm.npy": output.aux["analysis_raw_norm"],
        "recurrence_message.npy": output.aux["recurrence_message"],
        "prediction.npy": output.predictions,
    }
    for name, tensor in arrays.items():
        np.save(destination / name, tensor.detach().cpu().numpy().astype(np.float32))
    _write_history(destination, history)
    if resolved["data_protocol"] == "group_mean_mechanism_pretraining":
        evaluation_role = "mechanism_pretraining"
    elif bound["source_type"] == "validated_files":
        evaluation_role = "held_out_subject_test"
    else:
        evaluation_role = "sample_split"
    summary = {
        "status": "ok",
        "stage": resolved["stage"],
        "projection_mode": resolved["projection_mode"],
        "feedback": resolved["feedback"],
        "feedback_gate": float(output.aux["feedback_gate"]),
        "best_epoch": best_epoch,
        "best_validation_loss": best_score,
        "test_metrics": test_metrics,
        "selection_source": "validation_only",
        "test_evaluated_after_selection": True,
        "evaluation_role": evaluation_role,
        "held_out_claim": evaluation_role == "held_out_subject_test",
        "assignment_source": bound["assignment_manifest"]["assignment_source"],
    }
    _write_json(destination / "summary.json", summary)
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT,
            "checkpoint_kind": "inference_best",
            "resumable": False,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation": best_score,
            "stage": resolved["stage"],
            "behavior_mode": resolved["behavior_mode"],
            "immutable_config_sha256": immutable_config_hash,
            "provenance_sha256": provenance_hash,
            "parent_checkpoints": copy.deepcopy(
                getattr(model, "reported_parent_checkpoints", {})
            ),
            "stage1_handoff": copy.deepcopy(getattr(model, "stage1_handoff", None)),
        },
        destination / "inverse_inference_best.pt",
    )
    _write_artifact_manifest(destination)
    return summary


def train_residual_stage(
    model, loaders, config, output_dir, *, provenance=None, resume_checkpoint=None
):
    if config.get("stage") != "residual":
        raise ValueError("train_residual_stage requires stage=residual")
    return _train(
        model,
        loaders,
        config,
        output_dir,
        provenance=provenance,
        resume_checkpoint=resume_checkpoint,
    )


def train_joint_stage(
    model, loaders, config, output_dir, *, provenance=None, resume_checkpoint=None
):
    if config.get("stage") != "joint":
        raise ValueError("train_joint_stage requires stage=joint")
    return _train(
        model,
        loaders,
        config,
        output_dir,
        provenance=provenance,
        resume_checkpoint=resume_checkpoint,
    )


__all__ = [
    "hierarchy_objective",
    "initialize_reported_model",
    "load_stage1_handoff",
    "runtime_loader_bindings",
    "seed_everything",
    "set_trainable_stage",
    "tensor_content_record",
    "train_joint_stage",
    "train_residual_stage",
    "validate_training_config",
]
