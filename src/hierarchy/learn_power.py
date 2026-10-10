"""PNC Power-label initialization and decaying prior; separate from fixed grouping."""

import argparse
from pathlib import Path
import numpy as np
import yaml
from src.hierarchy.power import learn_power_hierarchy
from src.hierarchy.netsim_metrics import labels_to_onehot
from utils import save_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--features",
        type=Path,
        required=True,
        help="NPZ: X_node [N,D], W_node [N,N], G [T,N,N]",
    )
    p.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="NPY: zero-based Power system indices [N]",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/pnc/power_prior.yaml",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with np.load(args.features, allow_pickle=False) as f:
        features = {k: f[k] for k in ("X_node", "W_node", "G")}
    labels = np.load(args.labels, allow_pickle=False)
    if labels.dtype.kind not in "iu" or labels.ndim != 1:
        raise ValueError("Power labels must be one-dimensional integer indices")
    training = dict(
        cfg["training"], init_labels=labels, prior_labels=labels, device=args.device
    )
    selected_epoch = int(cfg["selected_epoch"])
    if not 1 <= selected_epoch <= int(training["epochs"]):
        raise ValueError("selected_epoch must be within training epochs")
    training["snapshot_epochs"] = [selected_epoch]
    result = learn_power_hierarchy(
        features, int(cfg["regions"]), int(cfg["seed"]), training
    )
    snapshot = next(
        item for item in result["snapshots"] if item["epoch"] == selected_epoch
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "S_soft.npy", snapshot["S_soft"])
    np.save(
        args.output_dir / "S_hard.npy",
        labels_to_onehot(snapshot["labels"], int(cfg["regions"])),
    )
    save_json(
        {
            "config": cfg,
            "history": result["history"],
            "selection": "prespecified epoch",
            "labels_file": str(args.labels),
        },
        args.output_dir / "summary.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
