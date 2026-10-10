"""Learn external node assignments from a strict causal-export manifest."""

from __future__ import annotations

import argparse
from utils import sha256_file as _sha256
import hashlib
import json
import platform
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import sklearn
import yaml

from src.hierarchy.clustering import SUPPORTED_METHODS
from src.features.causal_behavior import build_causal_features
from src.hierarchy.selection import (
    SELECTION_BASIS,
    SELECTION_TIE_BREAK,
    run_clustering,
)
from src.hierarchy.utils import write_json


CANONICAL_AXES = {
    "raw_graph": "S,T,N,N",
    "message_graph": "S,T,N,N",
    "node_states": "S,T,N,D",
}
MANIFEST_FIELDS = {
    "schema_version",
    "dataset_id",
    "graph_direction",
    "raw_graph_normalization",
    "message_graph_normalization",
    "time_semantics",
    "arrays",
    "splits",
    "upstream_export",
}
CONFIG_FIELDS = {
    "schema_version",
    "dataset_family",
    "status",
    "provenance",
    "input_contract",
    "methods",
    "k_values",
    "seeds",
    "features",
    "method_config",
    "selection",
}
TIME_FIELDS = {
    "raw_graph",
    "message_graph",
    "node_states",
    "hierarchy_states",
    "pairing_rule",
}
PAIRING_RULE = (
    "graph[t] is built from hierarchy_state_before[t]; "
    "hierarchy_states[t] is the state after that graph step"
)
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional labels/assignment used only for post-hoc ARI/NMI evaluation.",
    )
    return parser


def _load_mapping(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a mapping")
    return payload


def _json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value


def _exact_fields(value: Mapping[str, Any], expected: set[str], path: str) -> None:
    missing = sorted(expected - set(value))
    if missing:
        raise ValueError(f"{path} missing field(s): {', '.join(missing)}")
    unknown = sorted(set(value) - expected)
    if unknown:
        kind = "config" if path.startswith("config") else "manifest"
        raise ValueError(f"unknown {kind} field(s) at {path}: {', '.join(unknown)}")


def _sha256_value(value: Any, path: str) -> str:
    text = str(value)
    if not SHA256_PATTERN.fullmatch(text):
        raise ValueError(f"{path} must be a 64-character SHA256")
    return text.lower()


def _relative_file(root: Path, configured: Any, path: str) -> tuple[Path, str]:
    relative = Path(str(configured))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{path} must be a confined relative path")
    resolved_root = root.resolve()
    resolved = (resolved_root / relative).resolve()
    try:
        normalized = resolved.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"{path} escapes the manifest directory") from exc
    if not resolved.is_file():
        raise ValueError(f"{path} does not exist: {normalized}")
    return resolved, normalized


def _canonicalize(
    name: str, array: np.ndarray, axes: str
) -> tuple[np.ndarray, str | None]:
    compact = axes.replace(" ", "")
    canonical = CANONICAL_AXES[name]
    if compact == canonical:
        return np.asarray(array, dtype=np.float32), None
    if name in {"raw_graph", "message_graph"}:
        if compact == "T,N,N":
            return np.asarray(array[None, ...], dtype=np.float32), "T,N,N -> S,T,N,N"
        if compact == "S,N,N,T":
            return (
                np.asarray(array.transpose(0, 3, 1, 2), dtype=np.float32),
                "S,N,N,T -> S,T,N,N",
            )
        if compact == "N,N,T":
            migrated = array.transpose(2, 0, 1)[None, ...]
            return (
                np.asarray(migrated, dtype=np.float32),
                "N,N,T -> S,T,N,N",
            )
    if name == "node_states" and compact == "T,N,D":
        return (
            np.asarray(array[None, ...], dtype=np.float32),
            "T,N,D -> S,T,N,D",
        )
    raise ValueError(
        f"manifest arrays.{name}.axes={axes!r} cannot map explicitly to {canonical}"
    )


def _reject_supervised_fit_config(value: Any, prefix: str = "config") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            lowered = str(key).lower()
            forbidden = (
                lowered in {"reference", "labels", "ari", "nmi", "ground_truth"}
                or lowered.startswith("reference_")
                or lowered.endswith("_labels")
            )
            if forbidden:
                raise ValueError(
                    f"supervised field {prefix}.{key} is forbidden in clustering fit config"
                )
            _reject_supervised_fit_config(item, f"{prefix}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_supervised_fit_config(item, f"{prefix}[{index}]")


def _validate_config(config: Mapping[str, Any]) -> None:
    _exact_fields(config, CONFIG_FIELDS, "config")
    if config["schema_version"] != 1:
        raise ValueError("config.schema_version must be 1")
    if not isinstance(config["dataset_family"], str) or not config["dataset_family"]:
        raise ValueError("config.dataset_family must be a non-empty string")
    if not isinstance(config["status"], str) or not config["status"]:
        raise ValueError("config.status must be a non-empty string")
    provenance = _mapping(config["provenance"], "config.provenance")
    _exact_fields(provenance, {"source", "role", "note"}, "config.provenance")

    contract = _mapping(config["input_contract"], "config.input_contract")
    _exact_fields(
        contract,
        {
            "graph_direction",
            "raw_graph_normalization",
            "message_graph_normalization",
            "time_semantics",
            "accepted_behavior_modes",
            "checkpoint_kind",
            "selection_source_prefix",
        },
        "config.input_contract",
    )
    if contract["graph_direction"] != "source_to_target":
        raise ValueError(
            "config.input_contract.graph_direction must be source_to_target"
        )
    if contract["raw_graph_normalization"] != "sigmoid_probability":
        raise ValueError(
            "config.input_contract.raw_graph_normalization must be sigmoid_probability"
        )
    if contract["message_graph_normalization"] != "row_sum":
        raise ValueError(
            "config.input_contract.message_graph_normalization must be row_sum"
        )
    expected_time = _mapping(
        contract["time_semantics"], "config.input_contract.time_semantics"
    )
    _exact_fields(
        expected_time,
        {"raw_graph", "message_graph", "node_states", "pairing_rule"},
        "config.input_contract.time_semantics",
    )
    if expected_time != {
        "raw_graph": "pre_hierarchy_update",
        "message_graph": "pre_hierarchy_update",
        "node_states": "post_node_update",
        "pairing_rule": PAIRING_RULE,
    }:
        raise ValueError("config.input_contract.time_semantics is unsupported")
    behavior_modes = contract["accepted_behavior_modes"]
    if (
        not isinstance(behavior_modes, list)
        or not behavior_modes
        or not set(behavior_modes).issubset({"reported_experiment", "paper_equation"})
    ):
        raise ValueError("config.input_contract.accepted_behavior_modes is invalid")
    if contract["checkpoint_kind"] != "best_validation":
        raise ValueError(
            "config.input_contract.checkpoint_kind must be best_validation"
        )
    if contract["selection_source_prefix"] != "validation_only:":
        raise ValueError(
            "config.input_contract.selection_source_prefix must be validation_only:"
        )

    methods = config["methods"]
    if (
        not isinstance(methods, list)
        or not methods
        or len(set(methods)) != len(methods)
        or any(method not in SUPPORTED_METHODS for method in methods)
    ):
        raise ValueError(
            "config.methods must be a unique non-empty subset of the four supported methods"
        )
    for path, values, minimum in (
        ("config.k_values", config["k_values"], 2),
        ("config.seeds", config["seeds"], 0),
    ):
        if (
            not isinstance(values, list)
            or not values
            or len(set(values)) != len(values)
            or any(not isinstance(value, int) or value < minimum for value in values)
        ):
            raise ValueError(f"{path} must contain unique valid integers")

    features = _mapping(config["features"], "config.features")
    _exact_fields(
        features, {"eps", "input_schema", "similarity_weights"}, "config.features"
    )
    if float(features["eps"]) <= 0.0:
        raise ValueError("config.features.eps must be positive")
    input_schema = _mapping(features["input_schema"], "config.features.input_schema")
    _exact_fields(input_schema, set(CANONICAL_AXES), "config.features.input_schema")
    if dict(input_schema) != CANONICAL_AXES:
        raise ValueError("config.features.input_schema must use canonical axes")
    weights = _mapping(
        features["similarity_weights"], "config.features.similarity_weights"
    )
    _exact_fields(
        weights, {"graph", "hidden", "edge"}, "config.features.similarity_weights"
    )
    similarity_values = [float(weights[name]) for name in ("graph", "hidden", "edge")]
    if any(value < 0.0 for value in similarity_values) or not np.isclose(
        sum(similarity_values), 1.0
    ):
        raise ValueError("config feature similarity weights must sum to 1")

    method_config = _mapping(config["method_config"], "config.method_config")
    _exact_fields(method_config, {"common", "methods"}, "config.method_config")
    common = _mapping(method_config["common"], "config.method_config.common")
    _exact_fields(common, {"device"}, "config.method_config.common")
    configured_methods = _mapping(
        method_config["methods"], "config.method_config.methods"
    )
    unknown_methods = set(configured_methods) - set(methods)
    if unknown_methods:
        raise ValueError(
            "unknown config field(s) at config.method_config.methods: "
            + ", ".join(sorted(unknown_methods))
        )
    dmon_fields = {"epochs", "hidden_dim", "lr", "weight_decay"}
    for method, value in configured_methods.items():
        options = _mapping(value, f"config.method_config.methods.{method}")
        expected = dmon_fields if method == "dmon" else set()
        _exact_fields(options, expected, f"config.method_config.methods.{method}")

    selection = _mapping(config["selection"], "config.selection")
    _exact_fields(
        selection,
        {"basis", "supervised_metrics", "weights", "tie_break"},
        "config.selection",
    )
    if selection["basis"] != SELECTION_BASIS:
        raise ValueError(f"config.selection.basis must be {SELECTION_BASIS}")
    if selection["supervised_metrics"] != "posthoc_only":
        raise ValueError("config.selection.supervised_metrics must be posthoc_only")
    if selection["tie_break"] != SELECTION_TIE_BREAK:
        raise ValueError("config.selection.tie_break is unsupported")
    selection_weights = _mapping(selection["weights"], "config.selection.weights")
    _exact_fields(
        selection_weights,
        {"fidelity", "stability", "size_regularity"},
        "config.selection.weights",
    )
    values = [float(value) for value in selection_weights.values()]
    if any(value < 0.0 for value in values) or not np.isclose(sum(values), 1.0):
        raise ValueError("config.selection.weights must be nonnegative and sum to 1")
    _reject_supervised_fit_config(config)


def _validate_time_semantics(
    manifest_time: Mapping[str, Any], contract_time: Mapping[str, Any]
) -> None:
    _exact_fields(manifest_time, TIME_FIELDS, "manifest.time_semantics")
    for name in ("raw_graph", "message_graph", "node_states", "pairing_rule"):
        if manifest_time[name] != contract_time[name]:
            raise ValueError(
                f"manifest time semantics for {name} are incompatible with config"
            )
    if manifest_time["hierarchy_states"] != "post_hierarchy_update":
        raise ValueError("manifest time semantics for hierarchy_states are unsupported")


def _load_upstream_metadata(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    upstream_entry = _mapping(manifest["upstream_export"], "manifest.upstream_export")
    _exact_fields(upstream_entry, {"metadata"}, "manifest.upstream_export")
    metadata_entry = _mapping(
        upstream_entry["metadata"], "manifest.upstream_export.metadata"
    )
    _exact_fields(
        metadata_entry,
        {"path", "sha256"},
        "manifest.upstream_export.metadata",
    )
    metadata_path, relative_path = _relative_file(
        manifest_path.parent,
        metadata_entry["path"],
        "manifest.upstream_export.metadata.path",
    )
    declared_hash = _sha256_value(
        metadata_entry["sha256"], "manifest.upstream_export.metadata.sha256"
    )
    actual_hash = _sha256(metadata_path)
    if actual_hash != declared_hash:
        raise ValueError("manifest upstream metadata SHA256 does not match file")
    upstream = _load_mapping(metadata_path)
    required = {
        "schema_version",
        "dataset_id",
        "behavior_mode",
        "checkpoint_sha256",
        "checkpoint_kind",
        "selection_rule",
        "graph_direction",
        "raw_graph_normalization",
        "message_graph_normalization",
        "time_semantics",
        "dtype",
        "shapes",
    }
    missing = sorted(required - set(upstream))
    if missing:
        raise ValueError(
            "manifest upstream metadata missing field(s): " + ", ".join(missing)
        )
    if upstream["schema_version"] != 1:
        raise ValueError("manifest upstream metadata schema_version must be 1")
    if upstream["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("manifest dataset_id disagrees with upstream metadata")
    for name in (
        "graph_direction",
        "raw_graph_normalization",
        "message_graph_normalization",
    ):
        if upstream[name] != manifest[name] or upstream[name] != contract[name]:
            raise ValueError(f"manifest {name} disagrees with upstream/config")
    upstream_time = _mapping(
        upstream["time_semantics"], "manifest upstream time_semantics"
    )
    for name in TIME_FIELDS:
        if upstream_time.get(name) != manifest["time_semantics"][name]:
            raise ValueError(
                f"manifest time semantics for {name} disagree with upstream metadata"
            )
    behavior_modes = set(contract["accepted_behavior_modes"])
    if upstream["behavior_mode"] not in behavior_modes:
        raise ValueError("manifest upstream behavior_mode is not accepted by config")
    if upstream["checkpoint_kind"] != contract["checkpoint_kind"]:
        raise ValueError("manifest upstream checkpoint_kind is not validation-best")
    selection_rule = str(upstream["selection_rule"])
    if not selection_rule.startswith(str(contract["selection_source_prefix"])):
        raise ValueError("manifest upstream selection_rule is not validation-only")
    checkpoint_hash = _sha256_value(
        upstream["checkpoint_sha256"], "manifest upstream checkpoint_sha256"
    )
    provenance = {
        "metadata_relative_path": relative_path,
        "metadata_sha256": actual_hash,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_kind": upstream["checkpoint_kind"],
        "behavior_mode": upstream["behavior_mode"],
        "selection_rule": selection_rule,
    }
    return upstream, provenance


def _load_arrays(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    upstream: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, str]]:
    arrays = _mapping(manifest["arrays"], "manifest.arrays")
    _exact_fields(arrays, set(CANONICAL_AXES), "manifest.arrays")
    upstream_shapes = _mapping(upstream["shapes"], "manifest upstream shapes")
    loaded: dict[str, np.ndarray] = {}
    provenance: dict[str, Any] = {}
    migrations: dict[str, str] = {}
    for name in CANONICAL_AXES:
        entry = _mapping(arrays[name], f"manifest.arrays.{name}")
        _exact_fields(
            entry,
            {"path", "axes", "dtype", "shape", "sha256"},
            f"manifest.arrays.{name}",
        )
        array_path, relative_path = _relative_file(
            manifest_path.parent,
            entry["path"],
            f"manifest.arrays.{name}.path",
        )
        declared_hash = _sha256_value(entry["sha256"], f"manifest.arrays.{name}.sha256")
        actual_hash = _sha256(array_path)
        if declared_hash != actual_hash:
            raise ValueError(f"manifest arrays.{name} SHA256 does not match file")
        source = np.load(array_path, allow_pickle=False)
        declared_shape = entry["shape"]
        if (
            not isinstance(declared_shape, list)
            or any(not isinstance(value, int) or value < 1 for value in declared_shape)
            or list(source.shape) != declared_shape
        ):
            raise ValueError(
                f"manifest arrays.{name}.shape disagrees with loaded array"
            )
        if upstream_shapes.get(name) != declared_shape:
            raise ValueError(
                f"manifest arrays.{name}.shape disagrees with upstream metadata"
            )
        declared_dtype = str(entry["dtype"])
        if str(source.dtype) != declared_dtype or declared_dtype != str(
            upstream["dtype"]
        ):
            raise ValueError(
                f"manifest arrays.{name}.dtype disagrees with loaded/upstream dtype"
            )
        if declared_dtype != "float32":
            raise ValueError(f"manifest arrays.{name}.dtype must be float32")
        canonical, migration = _canonicalize(name, source, str(entry["axes"]))
        loaded[name] = canonical
        if migration is not None:
            migrations[name] = migration
        provenance[name] = {
            "relative_path": relative_path,
            "sha256": actual_hash,
            "dtype": declared_dtype,
            "source_shape": declared_shape,
            "source_axes": str(entry["axes"]).replace(" ", ""),
            "canonical_shape": list(canonical.shape),
            "canonical_axes": CANONICAL_AXES[name],
        }
    raw_shape = loaded["raw_graph"].shape
    if loaded["message_graph"].shape != raw_shape:
        raise ValueError(
            "manifest raw_graph and message_graph canonical shapes must match"
        )
    if loaded["node_states"].shape[:3] != raw_shape[:3]:
        raise ValueError(
            "manifest node_states subject/time/node axes must align with graphs"
        )
    return loaded, provenance, migrations


def _load_splits(
    manifest: Mapping[str, Any], subjects: int, times: int
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    splits = _mapping(manifest["splits"], "manifest.splits")
    _exact_fields(
        splits,
        {"index_semantics", "train", "validation", "test"},
        "manifest.splits",
    )
    if splits["index_semantics"] != "subject_time_pairs":
        raise ValueError("manifest splits.index_semantics must be subject_time_pairs")
    flat: dict[str, list[int]] = {}
    pairs: dict[str, list[list[int]]] = {}
    seen: set[int] = set()
    for name in ("train", "validation", "test"):
        values = splits[name]
        if not isinstance(values, list) or not values:
            raise ValueError(f"manifest splits.{name} must be a non-empty list")
        normalized_pairs: list[list[int]] = []
        normalized_flat: list[int] = []
        for pair in values:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(not isinstance(value, int) for value in pair)
            ):
                raise ValueError(
                    f"manifest splits.{name} must contain [subject,time] pairs"
                )
            subject, time = pair
            if not (0 <= subject < subjects and 0 <= time < times):
                raise ValueError(
                    f"manifest splits.{name} contains an out-of-range pair"
                )
            index = subject * times + time
            if index in seen:
                raise ValueError(f"manifest splits overlap at pair {pair}")
            seen.add(index)
            normalized_pairs.append([subject, time])
            normalized_flat.append(index)
        pairs[name] = normalized_pairs
        flat[name] = normalized_flat
    expected = set(range(subjects * times))
    if seen != expected:
        raise ValueError("manifest splits must partition every subject/time sample")
    provenance = {
        "index_semantics": "subject_time_pairs",
        "pairs": pairs,
        "flat_index_semantics": "subject_major_time_minor",
        "flat_indices": flat,
        "sha256": _json_sha256(pairs),
    }
    return flat, provenance


def _load_manifest_inputs(
    manifest_path: Path, manifest: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, list[int]], dict[str, Any], dict[str, str]]:
    _exact_fields(manifest, MANIFEST_FIELDS, "manifest")
    if manifest["schema_version"] != 1:
        raise ValueError("manifest schema_version must be 1")
    if not isinstance(manifest["dataset_id"], str) or not manifest["dataset_id"]:
        raise ValueError("manifest dataset_id must be a non-empty string")
    contract = _mapping(config["input_contract"], "config.input_contract")
    for name in (
        "graph_direction",
        "raw_graph_normalization",
        "message_graph_normalization",
    ):
        if manifest[name] != contract[name]:
            raise ValueError(f"manifest {name} is incompatible with config")
    manifest_time = _mapping(manifest["time_semantics"], "manifest.time_semantics")
    contract_time = _mapping(
        contract["time_semantics"], "config.input_contract.time_semantics"
    )
    _validate_time_semantics(manifest_time, contract_time)
    upstream, upstream_provenance = _load_upstream_metadata(
        manifest_path, manifest, contract
    )
    loaded, array_provenance, migrations = _load_arrays(
        manifest_path, manifest, upstream
    )
    subjects, times = loaded["raw_graph"].shape[:2]
    split_indices, split_provenance = _load_splits(manifest, subjects, times)
    source_provenance = {
        "schema_version": 1,
        "manifest_sha256": _sha256(manifest_path),
        "dataset_id": manifest["dataset_id"],
        "graph_direction": manifest["graph_direction"],
        "raw_graph_normalization": manifest["raw_graph_normalization"],
        "message_graph_normalization": manifest["message_graph_normalization"],
        "time_semantics": dict(manifest_time),
        "arrays": array_provenance,
        "splits": split_provenance,
        "upstream_export": upstream_provenance,
    }
    return loaded, split_indices, source_provenance, migrations


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = _load_mapping(args.manifest)
    config = _load_mapping(args.config)
    _validate_config(config)
    loaded, split_indices, source_provenance, migrations = _load_manifest_inputs(
        args.manifest, manifest, config
    )

    feature_config = config["features"]
    weights = feature_config["similarity_weights"]
    features = build_causal_features(
        loaded["raw_graph"],
        loaded["message_graph"],
        loaded["node_states"],
        split_indices=split_indices,
        source_provenance=source_provenance,
        eps=float(feature_config["eps"]),
        graph_weight=float(weights["graph"]),
        hidden_weight=float(weights["hidden"]),
        edge_weight=float(weights["edge"]),
    )
    reference = (
        None if args.reference is None else np.load(args.reference, allow_pickle=False)
    )
    run_clustering(
        features,
        methods=config["methods"],
        k_values=config["k_values"],
        seeds=config["seeds"],
        output_dir=args.output_dir,
        reference=reference,
        config=config,
    )
    write_json(
        args.output_dir / "run_metadata.json",
        {
            "schema_version": 2,
            "dataset_id": manifest["dataset_id"],
            "manifest_file": args.manifest.name,
            "manifest_sha256": _sha256(args.manifest),
            "config_file": args.config.name,
            "config_sha256": _sha256(args.config),
            "source_provenance": source_provenance,
            "split_indices": split_indices,
            "canonical_shapes": {
                name: list(value.shape) for name, value in loaded.items()
            },
            "canonical_axes": CANONICAL_AXES,
            "axis_migrations": migrations,
            "reference_role": (
                "not_provided" if args.reference is None else "posthoc_evaluation_only"
            ),
            "reference_used_for_fit_or_selection": False,
            "feature_metadata": features.metadata,
            "resolved_config": config,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
