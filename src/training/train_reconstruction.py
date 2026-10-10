"""Train one strict-manifest RHIP/BTR stage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml

from model import ResidualHierarchyModel
from src.training.reconstruction import (
    initialize_reported_model,
    load_stage1_handoff,
    runtime_loader_bindings,
    seed_everything,
    tensor_content_record,
    train_joint_stage,
    train_residual_stage,
    validate_training_config,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--manifest", required=True, type=Path)
    result.add_argument("--assignment", required=True, type=Path)
    result.add_argument("--config", required=True, type=Path)
    result.add_argument("--output-dir", required=True, type=Path)
    result.add_argument("--resume-checkpoint", type=Path)
    result.add_argument("--base-parent-manifest", type=Path)
    result.add_argument("--hierarchy-parent-manifest", type=Path)
    result.add_argument("--stage1-handoff-manifest", type=Path)
    return result


def _mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must be a mapping")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True),
        encoding="utf-8",
    )


def _exact(value: Mapping[str, Any], fields: set[str], name: str) -> None:
    missing, unknown = sorted(fields - set(value)), sorted(set(value) - fields)
    if missing or unknown:
        raise ValueError(
            f"{name} schema mismatch; missing={missing}, unknown={unknown}"
        )


def _relative(root: Path, text: Any) -> Path:
    value = Path(str(text))
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("artifact path must be confined relative")
    path = (root / value).resolve()
    path.relative_to(root.resolve())
    if not path.is_file():
        raise ValueError(f"artifact does not exist: {value}")
    return path


def _load_entry(root: Path, entry: Mapping[str, Any], name: str) -> np.ndarray:
    _exact(entry, {"path", "sha256", "dtype", "shape"}, name)
    path = _relative(root, entry["path"])
    if _sha(path) != str(entry["sha256"]).lower():
        raise ValueError(f"{name} SHA256 mismatch")
    value = np.load(path, allow_pickle=False)
    if str(value.dtype) != entry["dtype"] or list(value.shape) != entry["shape"]:
        raise ValueError(f"{name} dtype/shape mismatch")
    if str(value.dtype) != "float32" or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite float32")
    return value


def _checkpoint_reference(
    path: Path, expected_kind: str
) -> tuple[Path, dict[str, Any]]:
    manifest = _mapping(path)
    _exact(
        manifest,
        {"schema_version", "artifact_type", "checkpoint_kind", "path", "sha256"},
        f"{expected_kind} manifest",
    )
    if (
        manifest["schema_version"] != 1
        or manifest["artifact_type"] != "hbcl.inverse.checkpoint_ref.v1"
        or manifest["checkpoint_kind"] != expected_kind
    ):
        raise ValueError(f"{expected_kind} reference schema mismatch")
    checkpoint = _relative(path.parent, manifest["path"])
    declared = _sha256_value(manifest["sha256"], f"{expected_kind}.sha256")
    if _sha(checkpoint) != declared:
        raise ValueError(f"{expected_kind} checkpoint SHA256 mismatch")
    return checkpoint, {
        "manifest_path": str(path.resolve()),
        "manifest_sha256": _sha(path),
        "manifest": manifest,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": declared,
    }


def _validate_subject_splits(
    manifest: Mapping[str, Any], samples: int
) -> tuple[dict[str, list[int]], dict[str, list[str]]]:
    grouping_key = manifest["grouping_key"]
    if not isinstance(grouping_key, str) or not grouping_key.strip():
        raise ValueError("manifest.grouping_key must be a non-empty string")
    sample_group_ids = manifest["sample_group_ids"]
    sample_ids = manifest["sample_ids"]
    if (
        not isinstance(sample_ids, list)
        or len(sample_ids) != samples
        or len(set(sample_ids)) != samples
        or any(not isinstance(item, str) or not item.strip() for item in sample_ids)
    ):
        raise ValueError(
            "manifest.sample_ids must be unique non-empty strings per sample"
        )
    if (
        not isinstance(sample_group_ids, list)
        or len(sample_group_ids) != samples
        or any(
            not isinstance(item, str) or not item.strip() for item in sample_group_ids
        )
    ):
        raise ValueError(
            "manifest.sample_group_ids must contain one non-empty string per sample"
        )
    splits = manifest["split_indices"]
    if not isinstance(splits, Mapping):
        raise ValueError("manifest.split_indices must be a mapping")
    _exact(splits, {"train", "validation", "test"}, "manifest.split_indices")
    resolved: dict[str, list[int]] = {}
    for name in ("train", "validation", "test"):
        indices = splits[name]
        if (
            not isinstance(indices, list)
            or not indices
            or any(
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= samples
                for index in indices
            )
        ):
            raise ValueError(
                f"manifest.split_indices.{name} contains invalid sample indices"
            )
        resolved[name] = list(indices)
    seen = [
        index for name in ("train", "validation", "test") for index in resolved[name]
    ]
    if sorted(seen) != list(range(samples)) or len(seen) != len(set(seen)):
        raise ValueError("split_indices must partition samples")
    split_group_ids = {
        name: sorted({sample_group_ids[index] for index in resolved[name]})
        for name in ("train", "validation", "test")
    }
    group_sets = {name: set(values) for name, values in split_group_ids.items()}
    if (
        group_sets["train"] & group_sets["validation"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["validation"] & group_sets["test"]
    ):
        raise ValueError("train/validation/test subject/group sets must be disjoint")
    return resolved, split_group_ids


def _sha256_value(value: Any, name: str) -> str:
    text = str(value).lower()
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ValueError(f"{name} must be a 64-character SHA256")
    return text


def _validate_chunk_contract(
    root: Path,
    manifest: Mapping[str, Any],
    samples: int,
    tensor_chunk_length: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    chunking = manifest["chunking"]
    if not isinstance(chunking, Mapping):
        raise ValueError("manifest.chunking must be a mapping")
    _exact(
        chunking,
        {
            "policy",
            "chunk_length",
            "reset_boundaries",
            "source_intervals",
            "reset_ids",
            "source_manifest",
        },
        "manifest.chunking",
    )
    chunk_length = chunking["chunk_length"]
    if (
        chunking["policy"] != "reset_safe_no_crossing"
        or not isinstance(chunk_length, int)
        or isinstance(chunk_length, bool)
        or chunk_length < 1
        or chunk_length != tensor_chunk_length
    ):
        raise ValueError("chunking policy/length mismatch")
    source_entry = chunking["source_manifest"]
    if not isinstance(source_entry, Mapping):
        raise ValueError("manifest.chunking.source_manifest must be a mapping")
    _exact(source_entry, {"path", "sha256"}, "manifest.chunking.source_manifest")
    source_path = _relative(root, source_entry["path"])
    declared_sha256 = _sha256_value(
        source_entry["sha256"], "manifest.chunking.source_manifest.sha256"
    )
    actual_sha256 = _sha(source_path)
    if actual_sha256 != declared_sha256:
        raise ValueError("manifest.chunking.source_manifest SHA256 mismatch")
    source = _mapping(source_path)
    _exact(
        source,
        {
            "schema_version",
            "artifact_type",
            "dataset_id",
            "grouping_key",
            "sample_group_ids",
            "total_length",
            "reset_boundaries",
            "source_intervals",
            "reset_ids",
        },
        "chunk source manifest",
    )
    if (
        source["schema_version"] != 1
        or source["artifact_type"] != "hbcl.inverse.chunk_source.v1"
    ):
        raise ValueError("chunk source manifest schema is unsupported")
    for name in ("dataset_id", "grouping_key", "sample_group_ids"):
        if source[name] != manifest[name]:
            raise ValueError(f"chunk source manifest {name} mismatch")
    for name in ("reset_boundaries", "source_intervals", "reset_ids"):
        if source[name] != chunking[name]:
            raise ValueError(f"chunk source manifest {name} mismatch")
    total_length = source["total_length"]
    boundaries = chunking["reset_boundaries"]
    if (
        not isinstance(total_length, int)
        or isinstance(total_length, bool)
        or total_length < 1
        or not isinstance(boundaries, list)
        or len(boundaries) < 2
        or any(
            not isinstance(item, int) or isinstance(item, bool) for item in boundaries
        )
        or boundaries[0] != 0
        or boundaries[-1] != total_length
        or any(left >= right for left, right in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("chunk source reset_boundaries are invalid")
    intervals = chunking["source_intervals"]
    reset_ids = chunking["reset_ids"]
    if not isinstance(intervals, list) or len(intervals) != samples:
        raise ValueError("manifest.chunking.source_intervals must bind every sample")
    if (
        not isinstance(reset_ids, list)
        or len(reset_ids) != samples
        or any(not isinstance(item, str) or not item.strip() for item in reset_ids)
    ):
        raise ValueError("manifest.chunking.reset_ids must bind every sample")
    segment_to_reset: dict[int, str] = {}
    reset_to_segment: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    for sample_index, (interval, reset_id) in enumerate(zip(intervals, reset_ids)):
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or any(
                not isinstance(item, int) or isinstance(item, bool) for item in interval
            )
            or interval[0] < 0
            or interval[1] - interval[0] != chunk_length
        ):
            raise ValueError("each chunk source interval must match chunk_length")
        start, end = interval
        segment = next(
            (
                index
                for index, (left, right) in enumerate(zip(boundaries, boundaries[1:]))
                if left <= start and end <= right
            ),
            None,
        )
        if segment is None:
            raise ValueError("chunk source interval crosses reset boundary")
        if segment in segment_to_reset and segment_to_reset[segment] != reset_id:
            raise ValueError("one reset segment has conflicting reset_ids")
        if reset_id in reset_to_segment and reset_to_segment[reset_id] != segment:
            raise ValueError("one reset_id names multiple reset segments")
        segment_to_reset[segment] = reset_id
        reset_to_segment[reset_id] = segment
        records.append(
            {
                "sample_index": sample_index,
                "source_interval": [start, end],
                "reset_id": reset_id,
                "reset_segment": [boundaries[segment], boundaries[segment + 1]],
            }
        )
    source_record = {
        "path": Path(str(source_entry["path"])).as_posix(),
        "sha256": actual_sha256,
        "manifest": source,
    }
    return source_record, records


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    raw_config = _mapping(args.config)
    legacy = raw_config.get("projection_mode") == "block_mean"
    config = validate_training_config(raw_config)
    manifest = _mapping(args.manifest)
    _exact(
        manifest,
        {
            "schema_version",
            "artifact_type",
            "dataset_id",
            "arrays",
            "split_indices",
            "grouping_key",
            "sample_ids",
            "sample_group_ids",
            "chunking",
        },
        "manifest",
    )
    if (
        manifest["schema_version"] != 1
        or manifest["artifact_type"] != "hbcl.inverse.data.v1"
    ):
        raise ValueError("inverse manifest schema is unsupported")
    arrays_entry = manifest["arrays"]
    required = (
        {"node_states", "teacher_graph", "target"}
        if config["stage"] == "residual"
        else {"node_inputs", "teacher_graph", "target"}
    )
    _exact(arrays_entry, required, "manifest.arrays")
    arrays = {
        name: _load_entry(
            args.manifest.parent, arrays_entry[name], f"manifest.arrays.{name}"
        )
        for name in required
    }
    samples = arrays["teacher_graph"].shape[0]
    splits, split_group_ids = _validate_subject_splits(manifest, samples)
    source_manifest_record, chunk_records = _validate_chunk_contract(
        args.manifest.parent,
        manifest,
        samples,
        int(arrays["teacher_graph"].shape[1]),
    )
    assignment_manifest = _mapping(args.assignment)
    _exact(
        assignment_manifest,
        {
            "schema_version",
            "artifact_type",
            "assignment_source",
            "path",
            "sha256",
            "dtype",
            "shape",
        },
        "assignment",
    )
    if (
        assignment_manifest["schema_version"] != 1
        or assignment_manifest["artifact_type"] != "hbcl.assignment.v1"
    ):
        raise ValueError("assignment schema is unsupported")
    assignment = _load_entry(
        args.assignment.parent,
        {key: assignment_manifest[key] for key in ("path", "sha256", "dtype", "shape")},
        "assignment",
    )
    node_name = "node_states" if config["stage"] == "residual" else "node_inputs"

    def loader(indices):
        batch = {
            node_name: torch.from_numpy(arrays[node_name][indices]),
            "teacher_graph": torch.from_numpy(arrays["teacher_graph"][indices]),
            "target": torch.from_numpy(arrays["target"][indices]),
            "sample_ids": [manifest["sample_ids"][index] for index in indices],
            "group_ids": [manifest["sample_group_ids"][index] for index in indices],
        }
        return [batch]

    loaders = {name: loader(splits[name]) for name in ("train", "validation", "test")}
    architecture = dict(config.get("model", {}))
    hidden_dim = int(architecture.get("node_hidden_dim", 50))
    hierarchy_hidden = int(architecture.get("hierarchy_hidden_dim", 50))
    rank = int(architecture.get("residual_rank", 16))
    if min(hidden_dim, hierarchy_hidden, rank) < 1:
        raise ValueError("Model dimensions must be positive")
    if config["stage"] == "residual":
        input_dim = int(architecture.get("input_dim", 1))
        if arrays[node_name].shape[-1] != hidden_dim:
            raise ValueError(
                "Cached state dimension does not match model.node_hidden_dim"
            )
    else:
        input_dim = int(arrays[node_name].shape[-1])

    def model_factory():
        return ResidualHierarchyModel(
            assignment=torch.from_numpy(assignment),
            input_dim=input_dim,
            node_hidden_dim=hidden_dim,
            hierarchy_hidden_dim=hierarchy_hidden,
            residual_rank=rank,
            projection_mode=config["projection_mode"],
            probability_eps=config["probability_eps"],
            projection_eps=config["projection_eps"],
        )

    if config["behavior_mode"] == "reported_experiment":
        if args.base_parent_manifest is None or args.hierarchy_parent_manifest is None:
            raise ValueError(
                "reported_experiment requires --base-parent-manifest and --hierarchy-parent-manifest"
            )
        base_path, base_record = _checkpoint_reference(
            args.base_parent_manifest, "base_parent"
        )
        hierarchy_path, hierarchy_record = _checkpoint_reference(
            args.hierarchy_parent_manifest, "hierarchy_parent"
        )
        model = initialize_reported_model(
            model_factory,
            seed=config["seed"],
            base_checkpoint=base_path,
            base_sha256=base_record["checkpoint_sha256"],
            hierarchy_checkpoint=hierarchy_path,
            hierarchy_sha256=hierarchy_record["checkpoint_sha256"],
        )
        model.reported_parent_manifests = {
            "base_parent": base_record,
            "hierarchy_parent": hierarchy_record,
        }
        if config["stage"] == "joint":
            if args.stage1_handoff_manifest is None:
                raise ValueError(
                    "reported joint stage requires --stage1-handoff-manifest"
                )
            stage1_path, stage1_record = _checkpoint_reference(
                args.stage1_handoff_manifest, "inference_best"
            )
            load_stage1_handoff(
                model,
                stage1_path,
                expected_sha256=stage1_record["checkpoint_sha256"],
            )
            model.stage1_handoff_manifest = stage1_record
        elif args.stage1_handoff_manifest is not None:
            raise ValueError("stage1 handoff is valid only for stage=joint")
    else:
        if any(
            item is not None
            for item in (
                args.base_parent_manifest,
                args.hierarchy_parent_manifest,
                args.stage1_handoff_manifest,
            )
        ):
            raise ValueError("parent manifests are reserved for reported_experiment")
        seed_everything(config["seed"])
        model = model_factory()
    split_by_sample = {
        index: name
        for name in ("train", "validation", "test")
        for index in splits[name]
    }
    for record in chunk_records:
        sample_index = int(record["sample_index"])
        record["sample_id"] = manifest["sample_ids"][sample_index]
        record["group_id"] = manifest["sample_group_ids"][sample_index]
        record["split"] = split_by_sample[sample_index]
    validated_input = {
        "schema_version": 1,
        "artifact_type": "hbcl.inverse.validated_input.v1",
        "data": {
            "path": args.manifest.name,
            "sha256": _sha(args.manifest),
            "manifest": manifest,
        },
        "assignment": {
            "path": args.assignment.name,
            "sha256": _sha(args.assignment),
            "manifest": assignment_manifest,
        },
        "config": {
            "path": args.config.name,
            "sha256": _sha(args.config),
            "manifest": raw_config,
            "resolved": config,
        },
        "arrays": {name: dict(arrays_entry[name]) for name in sorted(arrays_entry)},
        "derived": {
            "grouping_key": manifest["grouping_key"],
            "sample_ids": list(manifest["sample_ids"]),
            "sample_ids_sha256": _json_sha(manifest["sample_ids"]),
            "sample_group_ids": list(manifest["sample_group_ids"]),
            "sample_group_ids_sha256": _json_sha(manifest["sample_group_ids"]),
            "split_indices": splits,
            "split_indices_sha256": _json_sha(splits),
            "split_group_ids": split_group_ids,
            "split_group_ids_sha256": _json_sha(split_group_ids),
            "chunk_records": chunk_records,
            "chunk_records_sha256": _json_sha(chunk_records),
            "chunk_source": source_manifest_record,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_bindings = runtime_loader_bindings(loaders, source_type="validated_files")
    split_arrays = {
        split: record["array_content_sha256"]
        for split, record in split_bindings.items()
    }
    split_membership = {
        split: record["membership_sha256"] for split, record in split_bindings.items()
    }
    validated_input["derived"]["split_array_content_sha256"] = split_arrays
    validated_input["derived"]["split_membership_sha256"] = split_membership
    _write_json(args.output_dir / "validated_input_manifest.json", validated_input)
    assignment_record = tensor_content_record(torch.from_numpy(assignment))
    provenance = {
        "schema_version": 2,
        "source_type": "validated_files",
        "assignment_manifest": {
            "schema_version": 2,
            "source_type": "validated_files",
            "assignment_source": assignment_manifest["assignment_source"],
            "manifest_sha256": _sha(args.assignment),
            "tensor_file_sha256": assignment_manifest["sha256"],
            "tensor_content_sha256": assignment_record["content_sha256"],
            "dtype": assignment_manifest["dtype"],
            "shape": assignment_manifest["shape"],
        },
        "teacher_manifest": {
            "schema_version": 2,
            "source_type": "validated_files",
            "manifest_sha256": _sha(args.manifest),
            "split_policy": "explicit_train_validation_test",
            "chunk_policy": "reset_safe_no_crossing",
            "split_array_content_sha256": split_arrays,
            "split_membership_sha256": split_membership,
            "chunk_records_sha256": validated_input["derived"]["chunk_records_sha256"],
        },
        "projection_manifest": {
            "schema_version": 2,
            "source_type": "validated_files",
            "assignment_tensor_content_sha256": assignment_record["content_sha256"],
            "projection_mode": config["projection_mode"],
            "eps": config["projection_eps"],
        },
        "validated_input_manifest": validated_input,
        "runtime_bindings": {
            "schema_version": 2,
            "source_type": "validated_files",
            "assignment": assignment_record,
            "splits": split_bindings,
        },
    }
    trainer = (
        train_residual_stage if config["stage"] == "residual" else train_joint_stage
    )
    trainer(
        model,
        loaders,
        config,
        args.output_dir,
        provenance=provenance,
        resume_checkpoint=args.resume_checkpoint,
    )
    if legacy:
        (args.output_dir / "migration_report.json").write_text(
            json.dumps({"block_mean": "btr", "migrated": True}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
