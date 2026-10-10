"""Frozen-backbone NetSim RHIP; joint PNC training is in reconstruction.py."""

from pathlib import Path
import json, time
import numpy as np
import torch
import torch.nn.functional as F
from module import ProjectedLowRankResidual, project_residual, combine_inverse_graphs
from src.training.netsim import seed_all, write


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fit(
    kind,
    seed,
    mode,
    rank,
    cache_path,
    backbone_dir,
    output_dir,
    epochs=400,
    device="cpu",
):
    output_root = Path(output_dir)
    run_dir = output_root / "rhip_runs" / f"{kind}_{mode}_r{rank}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "fit.json").exists():
        return read(run_dir / "fit.json")
    seed_all(seed)
    pack = np.load(cache_path)
    train = torch.tensor(pack["train"], device=device)
    val = torch.tensor(pack["val"], device=device)
    teacher = torch.tensor(pack["teacher"], device=device)
    folder = Path(backbone_dir)
    S = torch.tensor(np.load(folder / "S.npy"), device=device)
    block = torch.tensor(
        np.load(folder / "selected_validation.npz")["raw"], device=device
    )
    target = project_residual(
        torch.logit(teacher.clamp(1e-4, 1 - 1e-4))
        - torch.logit(block.clamp(1e-4, 1 - 1e-4)),
        S,
        mode,
        eps=1e-5,
    ).detach()
    seed_all(seed)
    decoder = ProjectedLowRankResidual(
        16, rank, 50, mode, gate_init=0.1, gate_max=2.0, eps=1e-5
    ).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.01)
    mask = ~torch.eye(50, dtype=torch.bool, device=device)
    teacher_direction = F.normalize(
        teacher[mask] - teacher[mask].mean(), dim=0, eps=1e-6
    )

    def objective(states, only_validation=False):
        residual, stats = decoder(states, S)
        effect = decoder.gate() * residual
        raw, _ = combine_inverse_graphs(block.expand_as(effect), effect, eps=1e-4)
        raw_mse = (raw - teacher).square().mean()
        off = raw[:, mask]
        center = F.normalize(off - off.mean(-1, keepdim=True), dim=-1, eps=1e-6)
        corr_loss = (1 - (center * teacher_direction).sum(-1)).mean()
        criterion = raw_mse + 0.05 * corr_loss
        loss = (
            criterion
            + 0.25 * (effect - target).square().mean()
            + 1e-4 * effect.square().mean()
            + stats["macro_leak"]
        )
        return (criterion if only_validation else loss), raw, effect

    best = float("inf")
    best_epoch = 0
    history = []
    start = 1
    started_at = time.time()
    if (run_dir / "latest.pt").exists():
        checkpoint = torch.load(run_dir / "latest.pt", weights_only=False)
        decoder.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        best = checkpoint["best"]
        best_epoch = checkpoint["best_epoch"]
        history = checkpoint["history"]
        start = checkpoint["epoch"] + 1
        torch.set_rng_state(checkpoint["rng"])
        (
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
            if torch.cuda.is_available()
            else None
        )
    for epoch in range(start, epochs + 1):
        decoder.train()
        ids = torch.randperm(len(train), device=device)
        for ix in ids.split(128):
            loss, _, _ = objective(train[ix])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
            optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            decoder.eval()
            with torch.no_grad():
                validation_loss = sum(
                    float(objective(x, True)[0]) * len(x) for x in val.split(256)
                ) / len(val)
            history.append(dict(epoch=epoch, validation_common=validation_loss))
            if validation_loss < best:
                best = validation_loss
                best_epoch = epoch
                torch.save(decoder.state_dict(), run_dir / "selected.pt")
            torch.save(
                dict(
                    model=decoder.state_dict(),
                    optimizer=optimizer.state_dict(),
                    best=best,
                    best_epoch=best_epoch,
                    history=history,
                    epoch=epoch,
                    rng=torch.get_rng_state(),
                    cuda_rng=(
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else []
                    ),
                ),
                run_dir / "latest.pt",
            )
            write(run_dir / "history.json", history)
            if epoch % 100 == 0:
                print(
                    "RHIP",
                    kind,
                    seed,
                    mode,
                    rank,
                    epoch,
                    round(validation_loss, 6),
                    round(time.time() - started_at),
                    flush=True,
                )
    result = dict(
        kind=kind,
        seed=seed,
        mode=mode,
        rank=rank,
        epochs=epochs,
        selected_epoch=best_epoch,
        validation_common=best,
        base_id=kind,
        selection="validation raw MSE + 0.05 correlation loss, identical across projection modes",
        trained_module="module.py::ProjectedLowRankResidual",
        feedback=False,
        frozen_backbone=True,
        cache_independent_initialization=True,
        wall_seconds=time.time() - started_at,
    )
    write(run_dir / "fit.json", result)
    return result
