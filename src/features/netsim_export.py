"""Train-only full-node export and held-out node-state cache for NetSim."""

from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from src.training.netsim_model import NetSimHBCL
from src.features.netsim import build_feature_package, write_json


@torch.no_grad()
def export(checkpoint, data_path, output_dir, device="cpu", sample_count=512):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = NetSimHBCL(50).to(device)
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    model.eval()
    data = loadmat(data_path, variable_names=["ts"])["ts"].astype(np.float32)[
        :, :, None
    ]
    train = data[:7000]
    data = (data - train.mean(0)) / np.maximum(train.std(0), 1e-8)
    ids = np.linspace(0, 6998, sample_count, dtype=int)
    x = torch.tensor(data[ids], device=device)
    s = torch.eye(50, device=device)
    _, p, m, _, b = model(x.unsqueeze(2), s)
    h = model.NR(x, model.H0.expand(len(x), -1, -1), m[..., 0])
    torch.save(
        dict(
            edge_prob_series=p[..., 0].cpu(),
            relative_edge_series=m[..., 0].cpu(),
            hidden_series=h.cpu(),
            edge_prob_mean=p[..., 0].mean(0).cpu(),
            logit_adj_mean=b[..., 0].mean(0).cpu(),
            hidden_mean=h.mean(0).cpu(),
            hidden_std=h.std(0, unbiased=False).cpu(),
        ),
        out / "hsl_input.pt",
    )
    features = build_feature_package(out, out / "features")
    pack = {"train": features["hidden"]}
    graph = torch.sigmoid(model.F0)
    message = graph / (graph.sum(-1, keepdim=True) + 1e-6)
    for name, lo, hi in [("val", 7000, 8500), ("test", 8500, len(data))]:
        states = []
        for start in range(lo, hi - 1, 256):
            x = torch.tensor(data[start : min(start + 256, hi - 1)], device=device)
            states.append(
                model.NR(
                    x, model.H0.expand(len(x), -1, -1), message.expand(len(x), -1, -1)
                )
                .cpu()
                .numpy()
            )
        pack[name] = np.concatenate(states)
    pack["teacher"] = graph.cpu().numpy()
    np.savez_compressed(out / "states.npz", **pack)
    write_json(
        out / "provenance.json",
        dict(
            checkpoint=str(checkpoint),
            normalization_fit="first_7000_only",
            export_indices=ids.tolist(),
            time_semantics="independent one-step states; no RHIP feedback",
        ),
    )
    return features, out / "states.npz"
