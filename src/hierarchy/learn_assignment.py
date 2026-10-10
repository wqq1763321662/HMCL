"""Train a differentiable assignment from a strict FeaturePackage manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.features.causal_behavior import FeaturePackage

from src.training.assignment import train_assignment, validate_training_config


ARRAY_NAMES = ("graphs", "X_graph", "X_hidden", "X_node", "W_node")
SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--num-clusters", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, help="Post-hoc labels only.")
    return parser


def _mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a mapping")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exact(value: Mapping[str, Any], fields: set[str], path: str) -> None:
    missing = sorted(fields - set(value))
    unknown = sorted(set(value) - fields)
    if missing or unknown:
        raise ValueError(
            f"{path} schema mismatch; missing={missing}, unknown={unknown}"
        )


def _relative(root: Path, value: Any, path: str) -> tuple[Path, str]:
    configured = Path(str(value))
    if configured.is_absolute() or ".." in configured.parts:
        raise ValueError(f"{path} must be a confined relative path")
    base = root.resolve()
    resolved = (base / configured).resolve()
    try:
        relative = resolved.relative_to(base).as_posix()
    except ValueError as exc:
        raise ValueError(f"{path} escapes the manifest directory") from exc
    if not resolved.is_file():
        raise ValueError(f"{path} does not exist")
    return resolved, relative


def _declared_sha(entry: Mapping[str, Any], path: Path, field: str) -> str:
    declared = str(entry["sha256"])
    if not SHA_PATTERN.fullmatch(declared) or _sha256(path) != declared.lower():
        raise ValueError(f"{field} SHA256 does not match file")
    return declared.lower()


def load_feature_manifest(path: Path) -> FeaturePackage:
    manifest = _mapping(path)
    _exact(
        manifest,
        {"schema_version", "artifact_type", "dataset_id", "metadata", "arrays"},
        "manifest",
    )
    if (
        manifest["schema_version"] != 1
        or manifest["artifact_type"] != "hbcl.cluster.FeaturePackage.v2"
    ):
        raise ValueError("manifest schema_version/artifact_type is unsupported")
    metadata_entry = manifest["metadata"]
    if not isinstance(metadata_entry, Mapping):
        raise ValueError("manifest.metadata must be a mapping")
    _exact(metadata_entry, {"path", "sha256"}, "manifest.metadata")
    metadata_path, metadata_relative = _relative(
        path.parent, metadata_entry["path"], "manifest.metadata.path"
    )
    metadata_sha = _declared_sha(metadata_entry, metadata_path, "manifest metadata")
    metadata = _mapping(metadata_path)
    if (
        metadata.get("schema_version") != 2
        or metadata.get("normalization_fit") != "train_only"
    ):
        raise ValueError("manifest feature metadata is not strict FeaturePackage v2")
    source = metadata.get("source_provenance")
    if (
        not isinstance(source, Mapping)
        or source.get("dataset_id") != manifest["dataset_id"]
    ):
        raise ValueError("manifest dataset_id disagrees with FeaturePackage provenance")
    entries = manifest["arrays"]
    if not isinstance(entries, Mapping):
        raise ValueError("manifest.arrays must be a mapping")
    _exact(entries, set(ARRAY_NAMES), "manifest.arrays")
    loaded: dict[str, np.ndarray] = {}
    provenance: dict[str, Any] = {}
    for name in ARRAY_NAMES:
        entry = entries[name]
        if not isinstance(entry, Mapping):
            raise ValueError(f"manifest.arrays.{name} must be a mapping")
        _exact(
            entry,
            {"path", "key", "dtype", "shape", "sha256"},
            f"manifest.arrays.{name}",
        )
        array_path, relative = _relative(
            path.parent, entry["path"], f"manifest.arrays.{name}.path"
        )
        array_sha = _declared_sha(entry, array_path, f"manifest arrays.{name}")
        container = np.load(array_path, allow_pickle=False)
        key = entry["key"]
        if isinstance(container, np.lib.npyio.NpzFile):
            if not isinstance(key, str) or key not in container.files:
                container.close()
                raise ValueError(f"manifest arrays.{name}.key is invalid")
            value = np.asarray(container[key])
            container.close()
        else:
            if key is not None:
                raise ValueError(f"manifest arrays.{name}.key must be null for .npy")
            value = np.asarray(container)
        if (
            str(value.dtype) != str(entry["dtype"])
            or list(value.shape) != entry["shape"]
        ):
            raise ValueError(f"manifest arrays.{name} dtype/shape mismatch")
        if str(value.dtype) != "float32":
            raise ValueError(f"manifest arrays.{name} must be float32")
        loaded[name] = value
        provenance[name] = {
            "relative_path": relative,
            "sha256": array_sha,
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "key": key,
        }
    enriched = dict(metadata)
    enriched["differentiable_input_manifest"] = {
        "manifest_sha256": _sha256(path),
        "metadata_relative_path": metadata_relative,
        "metadata_sha256": metadata_sha,
        "arrays": provenance,
    }
    return FeaturePackage(
        graphs=loaded["graphs"],
        X_graph=loaded["X_graph"],
        X_hidden=loaded["X_hidden"],
        X_node=loaded["X_node"],
        W_node=loaded["W_node"],
        metadata=enriched,
    )


def _posthoc(output_dir: Path, reference_path: Path) -> None:
    reference = np.load(reference_path, allow_pickle=False)
    truth = np.argmax(reference, axis=1) if reference.ndim == 2 else reference
    labels = np.load(output_dir / "labels.npy", allow_pickle=False)
    if truth.shape != labels.shape:
        raise ValueError("reference node count does not match assignment")
    labels_path = output_dir / "labels.npy"
    posthoc_path = output_dir / "metrics_posthoc.json"
    posthoc_path.write_text(
        json.dumps(
            {
                "ari": float(adjusted_rand_score(truth, labels)),
                "nmi": float(normalized_mutual_info_score(truth, labels)),
                "role": "posthoc_evaluation_only",
                "used_for_fit_or_selection": False,
                "reference": {
                    "sha256": _sha256(reference_path),
                    "dtype": str(reference.dtype),
                    "shape": list(reference.shape),
                },
                "assignment": {
                    "relative_path": "labels.npy",
                    "sha256": _sha256(labels_path),
                    "dtype": str(labels.dtype),
                    "shape": list(labels.shape),
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    manifest_path = output_dir / "artifact_manifest.json"
    artifact_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_manifest["files"][posthoc_path.name] = {
        "sha256": _sha256(posthoc_path),
        "size_bytes": int(posthoc_path.stat().st_size),
    }
    manifest_path.write_text(
        json.dumps(artifact_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = validate_training_config(_mapping(args.config))
    features = load_feature_manifest(args.manifest)
    train_assignment(
        features,
        args.num_clusters,
        config,
        args.output_dir,
        resume_checkpoint=args.resume_checkpoint,
    )
    if args.reference is not None:
        _posthoc(args.output_dir, args.reference)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
