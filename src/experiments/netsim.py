"""Reproduce the complete NetSim hierarchy/RHIP workflow with explicit paths."""

from pathlib import Path
import argparse
import hashlib
import json
import os

# Avoid uncontrolled nested BLAS threads; do not override user choices.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
import numpy as np
import torch
from scipy.io import loadmat
from src.training.netsim import run, write
from src.training.netsim_rhip import fit
from src.features.netsim_export import export
from src.hierarchy.netsim import discover, lag_affinity
from src.analysis.reconstruction import graph_metrics, projection_metrics
from module import ProjectedLowRankResidual, combine_inverse_graphs


@torch.no_grad()
def evaluate_rhip(result, cache_path, backbone_dir, output_dir, data_path, device):
    folder = (
        Path(output_dir)
        / "rhip_runs"
        / f"{result['kind']}_{result['mode']}_r{result['rank']}_s{result['seed']}"
    )
    pack = np.load(cache_path)
    states = torch.tensor(pack["test"], device=device)
    s = torch.tensor(np.load(backbone_dir / "S.npy"), device=device)
    block = torch.tensor(
        np.load(backbone_dir / "selected_validation.npz")["raw"], device=device
    )
    decoder = ProjectedLowRankResidual(
        16, result["rank"], 50, result["mode"], gate_init=0.1, gate_max=2.0, eps=1e-5
    ).to(device)
    decoder.load_state_dict(
        torch.load(folder / "selected.pt", map_location=device, weights_only=True)
    )
    decoder.eval()
    total, effects = torch.zeros_like(block), torch.zeros_like(block)
    for x in states.split(256):
        residual, _ = decoder(x, s)
        effect = decoder.gate() * residual
        raw, _ = combine_inverse_graphs(block.expand_as(effect), effect, eps=1e-4)
        total += raw.sum(0)
        effects += effect.sum(0)
    graph, effect = (total / len(states)).cpu().numpy(), (
        effects / len(states)
    ).cpu().numpy()
    sn, bn = s.cpu().numpy(), block.cpu().numpy()
    # No graph ground truth is passed to fit() or the checkpoint criterion.
    truth = loadmat(data_path, variable_names=["net"])["net"].mean(0) != 0
    summary = dict(
        **result,
        raw=graph_metrics(truth, graph),
        plain=graph_metrics(truth, bn),
        gate=float(decoder.gate()),
        **projection_metrics(sn, bn, graph, effect),
    )
    np.savez_compressed(folder / "graphs.npz", raw=graph, plain=bn, effect=effect, S=sn)
    write(folder / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original sim4.mat")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "configs/netsim/reproduction.json",
    )
    parser.add_argument("--profile", choices=["formal", "smoke"], default="formal")
    parser.add_argument("--seeds", nargs="+", type=int, default=[15, 25, 35, 45, 55])
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "reference",
            "random",
            "kmeans",
            "spectral",
            "dmon",
            "differentiable",
            "lag_spectral",
        ],
        default=[
            "reference",
            "random",
            "kmeans",
            "spectral",
            "dmon",
            "differentiable",
            "lag_spectral",
        ],
    )
    parser.add_argument(
        "--rhip-modes", nargs="+", choices=["btr", "strict"], default=["btr", "strict"]
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--assignment-variant",
        default="main",
        choices=[
            "main",
            "no_affinity",
            "no_balance",
            "no_entropy",
            "plus_block",
            "plus_feature",
        ],
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.profile == "smoke":
        config.update(full_epochs=1, assignment_epochs=2, rhip_epochs=2)
        config["downstream"]["epochs"] = 1
    out = args.output_dir.resolve()
    code_root = Path(__file__).resolve().parents[2]
    if out == code_root or code_root in out.parents:
        raise ValueError("Keep run outputs outside the release source directory")
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        profile=args.profile,
        config=config,
        seeds=args.seeds,
        methods=args.methods,
        rhip_modes=args.rhip_modes,
        assignment_variant=args.assignment_variant,
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        device=args.device,
        torch=torch.__version__,
        source_sha256={
            str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(code_root.rglob("*.py"))
            if "tests" not in p.parts
        },
        split="7000/1500/1500; train-only normalization; original concatenated boundaries retained",
        selection="validation only; graph truth and reference ARI evaluated post hoc",
        reference="reference fixed hierarchy is a labelled control, not an unsupervised result",
        rhip="frozen backbone, cached states, no closed-loop feedback",
    )
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Protocol/source changed: choose a new output directory")
    write(protocol_path, protocol)
    summaries = []
    for seed in args.seeds:
        name = f"full_s{seed}"
        cfg = dict(
            id=name,
            assignment="full",
            seed=seed,
            epochs=config["full_epochs"],
            loss_mode="raw",
            schedule=False,
        )
        summaries.append(run(cfg, args.data, out, args.device))
        features, cache = export(
            out / "runs" / name / "selected.pt",
            args.data,
            out / "features" / f"seed_{seed}",
            args.device,
        )
        train = loadmat(args.data, variable_names=["ts"])["ts"][:7000].astype(
            np.float32
        )[:, :, None]
        train = (train - train.mean(0)) / np.maximum(train.std(0), 1e-8)
        lag = lag_affinity(train)
        np.save(out / "features" / f"seed_{seed}" / "lag_affinity.npy", lag)
        for method in args.methods:
            name = f"{method}_k{config['k']}_s{seed}"
            cfg = dict(id=name, assignment=method, seed=seed, **config["downstream"])
            if method not in ("reference", "random"):
                path = discover(
                    features,
                    method,
                    config["k"],
                    seed,
                    out / "assignments" / name,
                    config["assignment_epochs"],
                    config["affinity_quantile"],
                    lag,
                    variant=args.assignment_variant,
                )
                cfg["assignment_path"] = str(path)
            summaries.append(run(cfg, args.data, out, args.device))
            for mode in args.rhip_modes:
                result = fit(
                    name,
                    seed,
                    mode,
                    config["rhip_rank"],
                    cache,
                    out / "runs" / name,
                    out,
                    config["rhip_epochs"],
                    args.device,
                )
                summaries.append(
                    evaluate_rhip(
                        result, cache, out / "runs" / name, out, args.data, args.device
                    )
                )
            write(
                out / "status.json",
                dict(state="running", seed=seed, completed_method=method),
            )
    write(out / "summary.json", summaries)
    write(
        out / "status.json",
        dict(state="completed", profile=args.profile, summary_rows=len(summaries)),
    )
    print(f"Completed {args.profile} workflow: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
