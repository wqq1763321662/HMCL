"""Train a static HBCL model from an explicit YAML configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.training.causal import fit_static_causal, fit_dynamic_causal
from utils import (
    claim_behavior_output_dir,
    load_yaml_config,
    save_json,
    temporal_train_val_test_split,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--splits",
        type=Path,
        help="Dynamic NPZ: train/validation/test window indices and subject_ids [windows]",
    )
    return parser


def _array_path(root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_yaml_config(args.config)
    data_config = config.get("data", {})
    timeseries = np.load(_array_path(args.data_root, data_config["timeseries"]))
    assignment = np.load(_array_path(args.data_root, data_config["assignment"]))
    protocol = config.get("training", {}).get("protocol", "static")
    if protocol == "dynamic":
        if args.splits is None or timeseries.ndim != 4:
            raise ValueError(
                "Dynamic training requires [window,node,time,feature] data and --splits"
            )
        with np.load(args.splits, allow_pickle=False) as manifest:
            indices = {name: manifest[name] for name in ("train", "validation", "test")}
            subjects = manifest["subject_ids"]
        if subjects.shape != (len(timeseries),):
            raise ValueError("subject_ids must align with windows")
        for name, idx in indices.items():
            if (
                idx.ndim != 1
                or idx.dtype.kind not in "iu"
                or not len(idx)
                or idx.min() < 0
                or idx.max() >= len(timeseries)
            ):
                raise ValueError(f"Invalid {name} window indices")
            if len(np.unique(idx)) != len(idx):
                raise ValueError("Repeated window indices")
        names = list(indices)
        for i, name in enumerate(names):
            for other in names[i + 1 :]:
                if set(subjects[indices[name]].tolist()) & set(
                    subjects[indices[other]].tolist()
                ):
                    raise ValueError("Subject leakage between splits")
        batch_size = int(config["training"].get("batch_size", 256))
        from torch.utils.data import DataLoader, TensorDataset

        def make_loader(name):
            generator = torch.Generator().manual_seed(int(config.get("seed", 80)))
            return DataLoader(
                TensorDataset(
                    torch.as_tensor(timeseries[indices[name]], dtype=torch.float32)
                ),
                batch_size=batch_size,
                shuffle=name == "train",
                generator=generator,
            )

        train, validation, test = [make_loader(name) for name in names]
        split_meta = {
            "rule": "explicit_disjoint_subjects",
            "normalization": "prepared upstream using training subjects only",
            "indices": {key: value.tolist() for key, value in indices.items()},
        }
    elif protocol == "static":
        train, validation, test, split_meta = temporal_train_val_test_split(timeseries)
    else:
        raise ValueError(f"Unsupported training protocol: {protocol}")
    output_dir = claim_behavior_output_dir(args.output_dir, config["behavior_mode"])
    model_config = config["model"]
    training = config.get("training", {})
    allowed = {
        "epochs",
        "batch_size",
        "input_step",
        "pred_step",
        "lr",
        "weight_decay",
        "grad_clip",
        "lambda_sparse",
        "lambda_entropy",
        "lambda_diversity",
        "sparsity_type",
        "selection_metric",
        "adj_sigmoid_tau_end",
        "adj_sigmoid_tau_warmup",
        "validation_graph_stability_weight",
    }
    fit_kwargs = {key: value for key, value in training.items() if key in allowed}
    resolved_config = {**config, "split": split_meta}
    resolved_config["data"] = {
        **config.get("data", {}),
        "split": "explicit_train_validation_test",
    }
    if protocol == "dynamic":
        for key in ("batch_size", "input_step", "pred_step"):
            fit_kwargs.pop(key, None)
        if "checkpoint_every" in training:
            fit_kwargs["checkpoint_every"] = training["checkpoint_every"]
        trainer = fit_dynamic_causal
        inputs = (train, validation, test)
    else:
        trainer = fit_static_causal
        inputs = tuple(
            torch.as_tensor(a, dtype=torch.float32) for a in (train, validation, test)
        )
    result = trainer(
        *inputs,
        torch.as_tensor(assignment, dtype=torch.float32),
        **model_config,
        checkpoint_dir=output_dir,
        dataset_id=config["dataset_id"],
        device=config.get("device", "cpu"),
        seed=int(config.get("seed", 620)),
        behavior_mode=config["behavior_mode"],
        resolved_config=resolved_config,
        **fit_kwargs,
    )
    save_json(
        {**resolved_config, "checkpoint": str(result.checkpoint_path)},
        output_dir / "resolved_config.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
