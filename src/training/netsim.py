"""Formal NetSim training; explicit paths, device and validation-only selection."""

from pathlib import Path
import json, time, random, hashlib
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from src.training.netsim_model import NetSimHBCL
from src.hierarchy.netsim import fixed_assignment
from src.analysis.reconstruction import graph_metrics as metrics


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(p)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(data, steps, shuffle):
    idx = np.arange(len(data) - steps)
    if shuffle:
        np.random.shuffle(idx)
    for pos in range(0, len(idx) - 127, 128):
        ids = torch.as_tensor(idx[pos : pos + 128], device=data.device)
        x = torch.stack([data[ids + j] for j in range(steps)], 2)
        y = torch.stack([data[ids + j + 1] for j in range(steps)], 2)
        yield x, y


@torch.no_grad()
def evaluate(model, data, S, steps):
    model.eval()
    total = 0
    loss = 0.0
    raw = msg = base = res = None
    # Include final partial batch in evaluation.
    for start in range(0, len(data) - steps, 256):
        ids = torch.arange(
            start, min(start + 256, len(data) - steps), device=data.device
        )
        x = torch.stack([data[ids + j] for j in range(steps)], 2)
        y = torch.stack([data[ids + j + 1] for j in range(steps)], 2)
        pred, p, m, r, b = model(x, S)
        n = len(ids)
        loss += float((pred - y).square().mean()) * n
        total += n
        vals = [z.mean((0, 3)).cpu().numpy() * n for z in [p, m, b, r]]
        if raw is None:
            raw, msg, base, res = vals
        else:
            raw += vals[0]
            msg += vals[1]
            base += vals[2]
            res += vals[3]
    return loss / total, raw / total, msg / total, base / total, res / total


def run(config, data_path, output_dir, device="cpu"):
    OUT = Path(output_dir)
    folder = OUT / "runs" / config["id"]
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (folder / "summary.json").exists():
        result = json.loads((folder / "summary.json").read_text())
        assert result["config_hash"] == digest
        return result
    write(folder / "config.json", config)
    write(folder / "status.json", {"state": "running", "config_hash": digest})
    seed_all(config["seed"])
    mat = loadmat(data_path)
    data = mat["ts"].astype(np.float32)[:, :, None]
    # Historical 10000-row concatenation retained for direct comparability.
    if config.get("all_data", False):
        mu = data.mean(0)
        sd = data.std(0)
        parts = [data, data, data]
    else:
        mu = data[:7000].mean(0)
        sd = data[:7000].std(0)
        parts = [data[:7000], data[7000:8500], data[8500:]]
    train, val, test = [
        torch.tensor((d - mu) / np.maximum(sd, 1e-8), device=device) for d in parts
    ]
    sa = (
        np.load(config["assignment_path"]).astype(np.float32)
        if config.get("assignment_path")
        else fixed_assignment(config["assignment"], config["seed"])
    )
    S = torch.tensor(sa, device=device)
    np.save(folder / "S.npy", S.cpu().numpy())
    model = NetSimHBCL(
        S.shape[1],
        config.get("residual", False),
        config.get("rank", 8),
        config.get("scale", 0.2),
        config.get("hidden", 16),
        config.get("residual_cap"),
    ).to(device)
    if config.get("warm_start"):
        source = Path(config["warm_start"])
        missing, unexpected = model.load_state_dict(
            torch.load(source, weights_only=True), strict=False
        )
        assert not unexpected and set(missing) <= {"rq.weight", "rk.weight", "rgate"}
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get("lr", 0.001))
    sched = (
        torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            [int(config["epochs"] * 0.5), int(config["epochs"] * 0.7)],
            gamma=0.5,
        )
        if config.get("schedule", True)
        else None
    )
    rows = []
    start = 1
    best = float("inf")
    best_epoch = 0
    previous = None
    if (folder / "latest.pt").exists():
        checkpoint = torch.load(folder / "latest.pt", weights_only=False)
        assert checkpoint["config_hash"] == digest
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rows = checkpoint["rows"]
        start = checkpoint["epoch"] + 1
        best = checkpoint["best"]
        best_epoch = checkpoint["best_epoch"]
        previous = checkpoint["previous"]
        if sched:
            sched.load_state_dict(checkpoint["scheduler"])
        np.random.set_state(checkpoint["np_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        (
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
            if torch.cuda.is_available()
            else None
        )
    started_at = time.time()
    steps = config.get("steps", 1)
    for ep in range(start, config["epochs"] + 1):
        frozen = ep <= config.get("freeze", 0)
        for name in ["NR", "fc_out", "f1", "f2"]:
            for param in getattr(model, name).parameters():
                param.requires_grad = not frozen
        model.H0.requires_grad = not frozen
        if config.get("freeze_backbone"):
            for name, param in model.named_parameters():
                param.requires_grad = name.startswith(("rq.", "rk.", "rgate"))
        model.train()
        ls = 0.0
        count = 0
        train_graph = np.zeros((50, 50))
        for x, y in batches(train, steps, True):
            optimizer.zero_grad()
            pred, p, m, r, b = model(x, S)
            g = (m if config.get("loss_mode", "message") == "message" else p).mean(-1)
            sp = (
                torch.log(g.abs() / 1e-4 + 1).mean()
                if config.get("sparsity", "log_sum") == "log_sum"
                else g.abs().mean()
            )
            ent = -(g.clamp_min(1e-8) * g.clamp_min(1e-8).log()).sum(-1).mean()
            loss = (
                (pred - y).square().mean()
                + config.get("sparse", 0.005) * sp
                + config.get("entropy", 0.001) * ent
                + config.get("res_penalty", 0) * r.square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            ls += float(loss.detach())
            count += 1
            if config.get("all_data"):
                train_graph += m.detach().mean((0, 3)).cpu().numpy()
        if sched:
            sched.step()
        vl, p, m, b, r = evaluate(model, val, S, steps)
        delta = 0.0 if previous is None else float(np.abs(p - previous).mean())
        previous = p.copy()
        proxy = vl + 0.01 * delta
        rows.append(
            dict(
                epoch=ep,
                train_loss=ls / count,
                val_mse=vl,
                val_proxy=proxy,
                graph_delta=delta,
                lr=optimizer.param_groups[0]["lr"],
            )
        )
        if ep >= config.get("min_epoch", 1) and proxy < best:
            best = proxy
            best_epoch = ep
            torch.save(model.state_dict(), folder / "selected.pt")
            np.savez_compressed(
                folder / "selected_validation.npz", raw=p, message=m, base=b, residual=r
            )
        if ep in [1, 5, 15, 30, 50, 75, 100, 125, 150, config["epochs"]]:
            np.savez_compressed(
                folder / f"graph_epoch_{ep:04d}.npz",
                raw=p,
                message=m,
                base=b,
                residual=r,
                training_message=train_graph / max(count, 1),
            )
        if ep % 5 == 0 or ep == config["epochs"]:
            write(folder / "history.json", rows)
            checkpoint = dict(
                config_hash=digest,
                epoch=ep,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=sched.state_dict() if sched else None,
                rows=rows,
                best=best,
                best_epoch=best_epoch,
                previous=previous,
                np_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=(
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
            )
            torch.save(checkpoint, folder / "latest.tmp")
            (folder / "latest.tmp").replace(folder / "latest.pt")
            print(
                config["id"],
                ep,
                "val",
                round(vl, 6),
                "elapsed",
                round(time.time() - started_at),
                flush=True,
            )
    # Checkpoint chosen before any ground-truth metric evaluation.
    model.load_state_dict(torch.load(folder / "selected.pt", weights_only=True))
    vl, p, m, b, r = evaluate(model, test, S, steps)
    np.savez_compressed(
        folder / "selected_test.npz", raw=p, message=m, base=b, residual=r
    )
    gt = (mat["net"].mean(0) != 0).astype(np.float32)
    sn = S.cpu().numpy()
    Q = sn @ np.linalg.pinv(sn)
    baseprob = 1 / (1 + np.exp(-b))
    out = dict(
        config=config,
        config_hash=digest,
        selected_epoch=best_epoch,
        val_proxy=best,
        test_mse=vl,
        raw=metrics(gt, p),
        message=metrics(gt, m),
        backbone=metrics(gt, baseprob),
        ari=float(adjusted_rand_score(np.arange(50) // 5, sn.argmax(1))),
        nmi=float(normalized_mutual_info_score(np.arange(50) // 5, sn.argmax(1))),
        residual_block_error=float(np.abs(Q @ r @ Q).max()),
        residual_norm_ratio=float(np.linalg.norm(r) / (np.linalg.norm(b) + 1e-9)),
        macro_probability_corr=float(
            np.corrcoef((Q @ p @ Q).ravel(), (Q @ baseprob @ Q).ravel())[0, 1]
        ),
        wall_seconds=time.time() - started_at,
    )
    trajectories = []
    for fp in folder.glob("graph_epoch_*.npz"):
        z = np.load(fp)
        trajectories.append(
            dict(
                epoch=int(fp.stem.split("_")[-1]),
                raw=metrics(gt, z["raw"]),
                message=metrics(gt, z["message"]),
                training_message=(
                    metrics(gt, z["training_message"])
                    if config.get("all_data")
                    else None
                ),
            )
        )
    write(folder / "posthoc_trajectory.json", trajectories)
    write(folder / "summary.json", out)
    write(folder / "status.json", {"state": "completed"})
    print("DONE", config["id"], "raw", out["raw"], "msg", out["message"], flush=True)
    return out
