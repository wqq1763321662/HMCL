"""PNC hierarchy learning from exported raw and row-normalized causal graphs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.features.pnc import build_rest_feature_package
from src.hierarchy.pnc import (
    projection_fidelity,
    summarize_candidates,
    select_representative_run,
)
from src.hierarchy.reported_clustering import run_method
from src.hierarchy.netsim_metrics import labels_to_onehot, assignment_health
from src.analysis.plotting import scale_selection
from utils import save_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raw",
        nargs="+",
        type=Path,
        required=True,
        help="One or more [T,N,N] NPY arrays",
    )
    p.add_argument(
        "--row",
        nargs="+",
        type=Path,
        required=True,
        help="Matching row-normalized arrays",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/pnc/hierarchy.yaml",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    if len(args.raw) != len(args.row):
        raise ValueError("raw and row lists must match")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_train = []
    row_train = []
    heldout = []
    splits = []
    for rp, mp in zip(args.raw, args.row):
        raw = np.load(rp)
        row = np.load(mp)
        if raw.shape != row.shape or len(raw) < 2:
            raise ValueError("Matching graph sequences required")
        end = max(
            1, min(len(raw) - 1, int(round(len(raw) * float(cfg["train_fraction"]))))
        )
        raw_train.append(raw[:end])
        row_train.append(row[:end])
        heldout.append(raw[end:])
        splits.append(dict(raw=str(rp), row=str(mp), boundary=end, total=len(raw)))
    features = build_rest_feature_package(
        np.concatenate(raw_train), np.concatenate(row_train)
    )
    heldout = np.concatenate(heldout)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "features.npz", **features)
    rows = []
    for method in cfg["methods"]:
        for k in cfg["k_values"]:
            for seed in cfg["seeds"]:
                folder = args.output_dir / method / f"k{k}_s{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                result = run_method(
                    method,
                    features,
                    k,
                    seed,
                    folder,
                    config=cfg.get("method_config", {}).get(method, {}),
                )
                labels = result["labels"]
                fidelity = projection_fidelity(heldout, labels)
                health = assignment_health(result["S_soft"])
                rows.append(
                    dict(
                        method=method,
                        K=k,
                        seed=seed,
                        labels=labels.tolist(),
                        fidelity=fidelity["fidelity"],
                        size_cv=health["size_cv"],
                    )
                )
                np.save(folder / "S_soft.npy", result["S_soft"])
                np.save(folder / "S_hard.npy", labels_to_onehot(labels, k))
    summary = summarize_candidates(rows, cfg["k_values"])
    pd.DataFrame(summary).to_csv(args.output_dir / "selection.csv", index=False)
    for method in cfg["methods"]:
        best = max(
            (r for r in summary if r["method"] == method),
            key=lambda r: (r["selection_score"], -r["K"]),
        )
        selected = select_representative_run(rows, method, best["K"])
        np.save(
            args.output_dir / f"{method}_selected.npy",
            labels_to_onehot(np.asarray(selected["labels"]), best["K"]),
        )
    save_json(
        dict(config=cfg, splits=splits, runs=rows, selection=summary),
        args.output_dir / "summary.json",
    )
    scale_selection(pd.DataFrame(summary), args.output_dir / "selection.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
