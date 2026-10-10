"""Export explicit HBCL graph and hidden-state tensors from a checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import platform
from pathlib import Path

import numpy as np
import torch

from model import HBCL
from src.training.causal import (
    assert_checkpoint_matches_config,
    restore_training_checkpoint,
)
from utils import (
    claim_behavior_output_dir,
    load_state_dict_safe,
    load_yaml_config,
    save_json,
    sha256_file,
    simple_batch_generator,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    return parser


def _array_path(root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_yaml_config(args.config)
    device = torch.device(args.device)
    checkpoint_payload = load_state_dict_safe(args.checkpoint, device=device)
    assert_checkpoint_matches_config(checkpoint_payload, config)
    data_config = config.get("data", {})
    data = torch.as_tensor(
        np.load(_array_path(args.data_root, data_config["timeseries"])),
        dtype=torch.float32,
    )
    assignment = torch.as_tensor(
        np.load(_array_path(args.data_root, data_config["assignment"])),
        dtype=torch.float32,
    )
    model = HBCL(**config["model"]).to(device)
    restore_training_checkpoint(model, checkpoint_payload, device=device)
    model.eval()
    training = config.get("training", {})
    input_step = int(training.get("input_step", 1))
    pred_step = int(training.get("pred_step", 1))
    batch_size = int(config.get("export_batch_size", 128))
    if data.ndim == 4:
        if data.size(2) < 2:
            raise ValueError("Dynamic windows need at least two time points")
        window_indices = [
            {
                "window": i,
                "input": [0, int(data.size(2) - 1)],
                "target": [1, int(data.size(2))],
            }
            for i in range(len(data))
        ]
        batches = (
            (chunk[:, :, :-1, :], chunk[:, :, 1:, :])
            for chunk in data.split(batch_size)
        )
    elif data.ndim == 3:
        window_indices = [
            {"input": [i - input_step, i], "target": [i, i + pred_step]}
            for i in range(input_step, data.size(0) - pred_step + 1)
        ]
        batches = simple_batch_generator(
            data, batch_size, input_step, pred_step, shuffle=False
        )
    else:
        raise ValueError("Expected [T,N,F] or [window,N,T,F] input")
    collected = {
        "raw_graph": [],
        "message_graph": [],
        "node_states": [],
        "hierarchy_states": [],
        "predictions": [],
    }
    with torch.no_grad():
        for x, _ in batches:
            output = model(x.to(device), assignment.to(device), structured=True)
            for key in collected:
                collected[key].append(getattr(output, key).detach().cpu().numpy())
    if not collected["raw_graph"]:
        raise ValueError("input data produced no export windows")
    output_dir = claim_behavior_output_dir(args.output_dir, config["behavior_mode"])
    arrays = {key: np.concatenate(value, axis=0) for key, value in collected.items()}
    for key, value in arrays.items():
        np.save(output_dir / f"{key}.npy", value)
    save_json(
        {
            "schema_version": 1,
            "dataset_id": checkpoint_payload["resolved_config"]["dataset_id"],
            "seed": int(checkpoint_payload["resolved_config"]["seed"]),
            "behavior_mode": checkpoint_payload["resolved_config"]["behavior_mode"],
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "graph_direction": "source_to_target",
            "raw_graph_normalization": checkpoint_payload["graph_semantics"][
                "raw_graph_normalization"
            ],
            "message_graph_normalization": checkpoint_payload["graph_semantics"][
                "message_graph_normalization"
            ],
            "selection_rule": (
                f"{checkpoint_payload['selection_source']}:"
                f"{checkpoint_payload['selection_metric']}"
            ),
            "checkpoint_kind": checkpoint_payload["checkpoint_kind"],
            "window_indices": window_indices,
            "assignment": {
                "shape": list(assignment.shape),
                "dtype": str(assignment.detach().cpu().numpy().dtype),
                "sha256": hashlib.sha256(
                    np.ascontiguousarray(assignment.detach().cpu().numpy()).tobytes()
                ).hexdigest(),
            },
            "time_semantics": {
                "raw_graph": "pre_hierarchy_update",
                "message_graph": "pre_hierarchy_update",
                "node_states": "post_node_update",
                "hierarchy_states": "post_hierarchy_update",
                "pairing_rule": (
                    "graph[t] is built from hierarchy_state_before[t]; "
                    "hierarchy_states[t] is the state after that graph step"
                ),
            },
            "dtype": str(arrays["raw_graph"].dtype),
            "shapes": {key: list(value.shape) for key, value in arrays.items()},
            "software": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "graph_semantics": checkpoint_payload["graph_semantics"],
            "resolved_config": checkpoint_payload["resolved_config"],
        },
        output_dir / "metadata.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
