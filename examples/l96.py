"""L96 example: fixed weak-prior grouping followed by HBCL causal learning.

Run from the repository root: python -m examples.l96 --output-dir ../l96_run
"""

import argparse
from pathlib import Path
import numpy as np
import torch
from examples.synthetic import simulate_lorenz_96
from utils import (
    make_contiguous_assignment,
    temporal_train_val_test_split,
    graph_eval_metrics,
    save_json,
)
from src.training.causal import fit_static_causal
from src.analysis.plotting import graph_comparison


def run(
    output_dir,
    *,
    nodes=128,
    length=500,
    regions=32,
    seed=15,
    epochs=502,
    device="cpu",
    plot=True,
):
    output_dir = Path(output_dir).resolve()
    root = Path(__file__).resolve().parents[1]
    if output_dir == root or root in output_dir.parents:
        raise ValueError("Keep outputs outside the repository")
    if (output_dir / "training_summary.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    x, truth = simulate_lorenz_96(p=nodes, T=length, F=40, seed=seed)
    train, val, test, split = temporal_train_val_test_split(x[:, :, None])
    assignment = make_contiguous_assignment(nodes, regions, device=device)
    config = dict(
        nodes=nodes,
        length=length,
        regions=regions,
        seed=seed,
        epochs=epochs,
        forcing=40,
        split=split,
        grouping="contiguous_fixed",
        graph_axes="target,source",
        selection="minimum validation loss; graph truth evaluated after selection",
        protocol="release example: train-only normalization and contiguous 70/15/15 split",
    )
    save_json(config, output_dir / "config.json")
    result = fit_static_causal(
        *[torch.from_numpy(a) for a in (train, val, test)],
        assignment,
        in_dim=1,
        hid_dim=50,
        num_nodes=nodes,
        num_regions=regions,
        checkpoint_dir=output_dir,
        dataset_id="lorenz96",
        device=device,
        seed=seed,
        epochs=epochs,
        batch_size=128,
        lr=0.002,
        do_prob=0.2,
        concat_h=True,
        node_share=False,
        lambda_sparse=0.01,
        lambda_entropy=0.001,
        sparsity_type="log_sum",
        selection_metric="val_loss",
    )
    graph = result.graph.detach().cpu().numpy()
    metrics = graph_eval_metrics(truth, graph, ignore_diagonal=True)
    selected = next(row for row in result.history if row["epoch"] == result.best_epoch)
    summary = dict(
        regions=regions,
        seed=seed,
        epochs=epochs,
        selected_epoch=result.best_epoch,
        val_loss=selected["val_loss"],
        metrics_off_diagonal=metrics,
    )
    save_json(summary, output_dir / "summary.json")
    np.savez_compressed(
        output_dir / "results.npz",
        timeseries=x,
        truth=truth,
        graph=graph,
        assignment=assignment.cpu().numpy(),
    )
    if plot:
        # Generator/model use [target, source]; plotting uses [source, target].
        graph_comparison(
            {"Ground truth": truth.T, "HBCL": graph.T}, output_dir / "graphs.png"
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=128)
    parser.add_argument("--length", type=int, default=500)
    parser.add_argument("--regions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=502)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    print(run(**vars(args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
