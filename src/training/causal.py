"""Oracle-free static and dynamic training loops for HBCL.

The public trainers preserve the optimizer schedule and graph-loss axes used by
the reported author code while keeping checkpoint selection strictly on held-out
validation fields. The test split is consumed only after the selected
checkpoint has been restored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Mapping

import numpy as np
import torch
from torch import nn

from model import HBCL, scheduled_adj_sigmoid_tau
from utils import (
    BehaviorMode,
    estimate_dynamic_graph_from_model,
    estimate_static_graph_from_model,
    graph_eval_metrics,
    load_legacy_checkpoint,
    load_state_dict_safe,
    loss_diversity,
    loss_entropy,
    loss_sparsity,
    save_json,
    set_random_seed,
    simple_batch_generator,
    teacher_consistency_loss,
)


CHECKPOINT_FORMAT = "hbcl.base.checkpoint.v1"
TrainingPath = Literal["static", "dynamic"]


@dataclass
class TrainingResult:
    """Training artifacts; tuple-unpacking yields ``(model, graph)``."""

    model: HBCL
    graph: torch.Tensor
    checkpoint_path: Path
    summary_path: Path
    history: list[dict[str, Any]]
    best_epoch: int
    selection_metric: str
    post_selection_test_metrics: dict[str, float] | None = None
    evaluation_split: str = "test"

    def __iter__(self) -> Iterator[Any]:
        yield self.model
        yield self.graph


def select_best_validation_row(
    rows: Iterable[Mapping[str, Any]],
    *,
    min_epoch: int = 1,
    selection_metric: str = "val_proxy",
    maximize: bool | None = None,
) -> dict[str, Any]:
    """Select using a validation field only; test fields are never inspected."""

    if not selection_metric.startswith("val_"):
        raise ValueError("checkpoint selection_metric must be a validation field")
    eligible = [
        dict(row)
        for row in rows
        if int(row.get("epoch", 0)) >= min_epoch
        and selection_metric in row
        and np.isfinite(float(row[selection_metric]))
    ]
    if not eligible:
        raise ValueError(f"no eligible rows contain {selection_metric!r}")
    if maximize is None:
        maximize = any(
            token in selection_metric.lower()
            for token in ("auc", "accuracy", "precision", "recall", "f1")
        )
    chosen = (max if maximize else min)(
        eligible, key=lambda row: float(row[selection_metric])
    )
    chosen["selection_metric"] = selection_metric
    return chosen


def build_reported_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int
) -> torch.optim.lr_scheduler.MultiStepLR:
    """Return the schedule used by both canonical author trainers."""

    if epochs < 1:
        raise ValueError("epochs must be positive")
    milestones = [int(epochs * 0.5), int(epochs * 0.7)]
    return torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.5
    )


def validation_proxy(
    validation_loss: float,
    current_validation_graph: torch.Tensor,
    reference_validation_graph: torch.Tensor,
    *,
    graph_stability_weight: float,
) -> tuple[float, float]:
    """Combine validation reconstruction/regularization loss and graph drift.

    Both graph arguments must be estimated exclusively from validation data.
    The reference is the previous epoch's validation graph (or the untrained
    validation graph for epoch one); test data and ground truth are never read.
    """

    if graph_stability_weight < 0.0:
        raise ValueError("graph_stability_weight must be non-negative")
    if current_validation_graph.shape != reference_validation_graph.shape:
        raise ValueError("validation graph shapes must match")
    stability = float(
        nn.functional.mse_loss(
            current_validation_graph,
            reference_validation_graph,
        ).detach()
    )
    proxy = float(validation_loss) + float(graph_stability_weight) * stability
    return proxy, stability


def _aligned_prediction(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if prediction.size(2) == target.size(2):
        return prediction
    if target.size(2) == 1:
        return prediction[:, :, -1:, :]
    raise ValueError("prediction and target time dimensions cannot be aligned")


def _loss_graphs(
    model: HBCL,
    output: Any,
    *,
    training_path: TrainingPath,
    behavior_mode: BehaviorMode,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return graph regularizer and time-averaged teacher tensors.

    The reported dynamic trainer consumed the historical ``[B,N,N,T]`` graph
    directly. Static training averaged time first. ``paper_equation`` keeps
    node axes last so its explicit mask represents the paper's ``i != j`` sums.
    """

    graph_time_major = (
        output.raw_graph if model.adj_loss_mode == "raw" else output.message_graph
    )
    teacher_graph = graph_time_major.mean(dim=1)
    if behavior_mode is BehaviorMode.PAPER_EQUATION:
        return graph_time_major, teacher_graph
    if training_path == "dynamic":
        return graph_time_major.movedim(1, -1), teacher_graph
    return teacher_graph, teacher_graph


def _loss_terms(
    model: HBCL,
    x: torch.Tensor,
    y: torch.Tensor,
    assignment: torch.Tensor,
    *,
    training_path: TrainingPath,
    lambda_sparse: float,
    lambda_entropy: float,
    lambda_diversity: float,
    sparsity_type: str,
    behavior_mode: BehaviorMode,
    teacher_A: np.ndarray | torch.Tensor | None,
    lambda_teacher_node: float,
    lambda_teacher_hier: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    output = model(x, assignment, structured=True)
    reconstruction = nn.functional.mse_loss(
        _aligned_prediction(output.predictions, y), y
    )
    graph, teacher_graph = _loss_graphs(
        model,
        output,
        training_path=training_path,
        behavior_mode=behavior_mode,
    )
    ignore_diagonal = behavior_mode is BehaviorMode.PAPER_EQUATION
    sparse = lambda_sparse * loss_sparsity(
        graph, sparsity_type, ignore_diagonal=ignore_diagonal
    )
    entropy = (
        lambda_entropy * loss_entropy(graph, ignore_diagonal=ignore_diagonal)
        if lambda_entropy > 0.0
        else graph.new_zeros(())
    )
    diversity = (
        lambda_diversity
        * loss_diversity(
            graph,
            behavior_mode=behavior_mode,
            ignore_diagonal=ignore_diagonal,
        )
        if lambda_diversity > 0.0
        else graph.new_zeros(())
    )
    teacher, _, _ = teacher_consistency_loss(
        teacher_graph,
        assignment,
        teacher_A,
        lambda_teacher_node,
        lambda_teacher_hier,
        ignore_diagonal,
    )
    total = reconstruction + sparse + entropy + diversity + teacher
    return total, {
        "reconstruction": float(reconstruction.detach()),
        "sparsity": float(sparse.detach()),
        "entropy": float(entropy.detach()),
        "diversity": float(diversity.detach()),
        "teacher": float(teacher.detach()),
    }


def _json_safe_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(value), default=str))


def _require_resolved_config(config: Mapping[str, Any]) -> None:
    required = (
        "schema_version",
        "dataset_id",
        "behavior_mode",
        "seed",
        "model",
        "training",
        "data",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(
            "resolved_config is missing required fields: " + ", ".join(missing)
        )
    BehaviorMode(config["behavior_mode"])
    for key in ("model", "training", "data"):
        if not isinstance(config[key], Mapping):
            raise ValueError(f"resolved_config.{key} must be a mapping")


def _graph_semantics(
    model: HBCL, *, schedule_epoch: int, schedule_total_epochs: int
) -> dict[str, Any]:
    return {
        "adj_message_mode": model.adj_message_mode,
        "adj_loss_mode": model.adj_loss_mode,
        "adj_sigmoid_tau": float(model.adj_sigmoid_tau),
        "schedule_epoch": int(schedule_epoch),
        "schedule_total_epochs": int(schedule_total_epochs),
        "raw_graph_normalization": "sigmoid_probability",
        "message_graph_normalization": (
            "row_sum" if model.adj_message_mode == "row_norm" else "none"
        ),
    }


def save_training_checkpoint(
    model: HBCL,
    destination: str | Path,
    *,
    epoch: int,
    total_epochs: int,
    selection_metric: str,
    validation_value: float,
    resolved_config: Mapping[str, Any],
    checkpoint_kind: str = "best_validation",
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> Path:
    """Save weights plus every non-state graph semantic needed for replay."""

    _require_resolved_config(resolved_config)
    selection_sources = {
        "best_validation": "validation_only",
        "periodic": "epoch_schedule",
        "final": "training_completion",
    }
    if checkpoint_kind not in selection_sources:
        raise ValueError("checkpoint_kind must be best_validation, periodic, or final")
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    config = _json_safe_mapping(resolved_config)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT,
        "checkpoint_kind": checkpoint_kind,
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "selection_metric": selection_metric,
        "selection_source": selection_sources[checkpoint_kind],
        "validation_value": float(validation_value),
        "resolved_config": config,
        "graph_semantics": _graph_semantics(
            model,
            schedule_epoch=epoch,
            schedule_total_epochs=total_epochs,
        ),
        "provenance": config.get("provenance", {"teacher": None}),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, destination_path)
    return destination_path


def _release_checkpoint_payload(
    checkpoint: str | Path | Mapping[str, Any],
    device: str | torch.device,
) -> Mapping[str, Any]:
    payload = (
        load_state_dict_safe(checkpoint, device)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    if payload.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError(
            "release checkpoint metadata is required; legacy checkpoints may only "
            "be used as explicit trusted initialization inputs"
        )
    for key in (
        "checkpoint_kind",
        "resolved_config",
        "graph_semantics",
        "selection_metric",
        "selection_source",
    ):
        if key not in payload:
            raise ValueError(f"release checkpoint metadata is missing {key!r}")
    expected_sources = {
        "best_validation": "validation_only",
        "periodic": "epoch_schedule",
        "final": "training_completion",
    }
    checkpoint_kind = payload["checkpoint_kind"]
    if checkpoint_kind not in expected_sources:
        raise ValueError("release checkpoint has invalid checkpoint_kind")
    if payload["selection_source"] != expected_sources[checkpoint_kind]:
        raise ValueError(
            "release checkpoint provenance is inconsistent with checkpoint_kind"
        )
    _require_resolved_config(payload["resolved_config"])
    return payload


def restore_training_checkpoint(
    model: HBCL,
    checkpoint: str | Path | Mapping[str, Any],
    *,
    device: str | torch.device = "cpu",
) -> Mapping[str, Any]:
    """Restore model tensors and non-state graph semantics."""

    payload = _release_checkpoint_payload(checkpoint, device)
    load_legacy_checkpoint(model, payload, device=device)
    semantics = payload["graph_semantics"]
    if not isinstance(semantics, Mapping):
        raise ValueError("checkpoint graph_semantics must be a mapping")
    message_mode = semantics.get("adj_message_mode")
    loss_mode = semantics.get("adj_loss_mode")
    tau = semantics.get("adj_sigmoid_tau")
    if message_mode not in {"row_norm", "raw"}:
        raise ValueError("checkpoint has invalid adj_message_mode")
    if loss_mode not in {"raw", "message"}:
        raise ValueError("checkpoint has invalid adj_loss_mode")
    if tau is None or float(tau) <= 0.0:
        raise ValueError("checkpoint has invalid adj_sigmoid_tau")
    model.adj_message_mode = str(message_mode)
    model.adj_loss_mode = str(loss_mode)
    model.set_adj_sigmoid_tau(float(tau))
    return payload


def assert_checkpoint_matches_config(
    checkpoint_payload: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    """Fail closed when export configuration changes checkpoint semantics."""

    payload = _release_checkpoint_payload(checkpoint_payload, "cpu")
    if payload["checkpoint_kind"] != "best_validation":
        raise ValueError("feature export requires checkpoint_kind='best_validation'")
    saved = payload["resolved_config"]
    paths = [
        ("dataset_id",),
        ("behavior_mode",),
        ("seed",),
        ("model", "in_dim"),
        ("model", "hid_dim"),
        ("model", "num_nodes"),
        ("model", "num_regions"),
        ("model", "do_prob"),
        ("model", "concat_h"),
        ("model", "node_share"),
        ("model", "adj_message_mode"),
        ("model", "adj_loss_mode"),
        ("model", "adj_sigmoid_tau"),
        ("training", "input_step"),
        ("training", "pred_step"),
        ("training", "selection_metric"),
        ("training", "adj_sigmoid_tau_end"),
        ("training", "adj_sigmoid_tau_warmup"),
        ("training", "validation_graph_stability_weight"),
        ("data", "timeseries"),
        ("data", "assignment"),
    ]

    def read_path(root: Mapping[str, Any], path: tuple[str, ...]) -> Any:
        current: Any = root
        for part in path:
            if not isinstance(current, Mapping) or part not in current:
                return None
            current = current[part]
        return current

    mismatches = []
    defaults = {
        ("model", "do_prob"): 0.0,
        ("model", "concat_h"): False,
        ("model", "node_share"): False,
        ("model", "adj_message_mode"): "row_norm",
        ("model", "adj_loss_mode"): "raw",
        ("model", "adj_sigmoid_tau"): 1.0,
        ("training", "input_step"): 1,
        ("training", "pred_step"): 1,
        ("training", "selection_metric"): "val_loss",
        ("training", "adj_sigmoid_tau_end"): None,
        ("training", "adj_sigmoid_tau_warmup"): 0,
        ("training", "validation_graph_stability_weight"): 1.0,
    }
    for path in paths:
        current_value = read_path(config, path)
        saved_value = read_path(saved, path)
        if current_value is None and path in defaults:
            current_value = defaults[path]
        if saved_value is None and path in defaults:
            saved_value = defaults[path]
        if current_value != saved_value:
            mismatches.append(
                f"{'.'.join(path)}: config={current_value!r}, "
                f"checkpoint={saved_value!r}"
            )
    if mismatches:
        raise ValueError(
            "checkpoint/config semantic mismatch: " + "; ".join(mismatches)
        )


def _teacher_provenance(
    teacher_A: np.ndarray | torch.Tensor | None,
    teacher_provenance: str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if teacher_A is None:
        return None
    if teacher_provenance is None:
        raise ValueError(
            "teacher_A requires teacher_provenance and is an optimization "
            "regularizer, not ground-truth adjacency"
        )
    return {
        "role": "optimization_regularizer_not_ground_truth_adjacency",
        "source": (
            _json_safe_mapping(teacher_provenance)
            if isinstance(teacher_provenance, Mapping)
            else str(teacher_provenance)
        ),
    }


def _resolved_config(
    *,
    dataset_id: str,
    behavior_mode: BehaviorMode,
    seed: int,
    model: Mapping[str, Any],
    training: Mapping[str, Any],
    teacher: dict[str, Any] | None,
) -> dict[str, Any]:
    if not dataset_id or dataset_id == "unspecified":
        raise ValueError("dataset_id must explicitly identify the training dataset")
    return {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "behavior_mode": behavior_mode.value,
        "seed": int(seed),
        "model": dict(model),
        "training": dict(training),
        "data": {"split": "explicit_train_validation_test"},
        "provenance": {"teacher": teacher},
    }


def _validate_fit_inputs(
    train_data: Any, validation_data: Any, test_data: Any, epochs: int
) -> None:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if (
        train_data is validation_data
        or validation_data is test_data
        or train_data is test_data
    ):
        raise ValueError(
            "train, validation, and test inputs must be explicit distinct objects"
        )


def fit_static_causal(
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    test_data: torch.Tensor,
    S_m: torch.Tensor,
    in_dim: int,
    hid_dim: int,
    num_nodes: int,
    num_regions: int,
    *,
    checkpoint_dir: str | Path,
    dataset_id: str,
    device: str | torch.device = "cpu",
    seed: int = 620,
    epochs: int = 200,
    batch_size: int = 128,
    input_step: int = 1,
    pred_step: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    grad_clip: float | None = 5.0,
    lambda_sparse: float = 1e-3,
    lambda_entropy: float = 0.0,
    lambda_diversity: float = 0.0,
    sparsity_type: str = "l1",
    selection_metric: str = "val_loss",
    behavior_mode: BehaviorMode | str = BehaviorMode.REPORTED_EXPERIMENT,
    adj_true: np.ndarray | torch.Tensor | None = None,
    teacher_A: np.ndarray | torch.Tensor | None = None,
    teacher_provenance: str | Mapping[str, Any] | None = None,
    lambda_teacher_node: float = 0.0,
    lambda_teacher_hier: float = 0.0,
    do_prob: float = 0.0,
    concat_h: bool = False,
    node_share: bool = False,
    adj_message_mode: str = "row_norm",
    adj_loss_mode: str = "raw",
    adj_sigmoid_tau: float = 1.0,
    adj_sigmoid_tau_end: float | None = None,
    adj_sigmoid_tau_warmup: int = 0,
    validation_graph_stability_weight: float = 1.0,
    init_checkpoint: str | Path | Mapping[str, Any] | None = None,
    resolved_config: Mapping[str, Any] | None = None,
) -> TrainingResult:
    """Fit on training windows, select on validation, and evaluate on test."""

    _validate_fit_inputs(train_data, validation_data, test_data, epochs)
    mode = BehaviorMode(behavior_mode)
    teacher_meta = _teacher_provenance(teacher_A, teacher_provenance)
    device_obj = torch.device(device)
    set_random_seed(seed)
    model_kwargs = {
        "in_dim": int(in_dim),
        "hid_dim": int(hid_dim),
        "num_nodes": int(num_nodes),
        "num_regions": int(num_regions),
        "do_prob": float(do_prob),
        "concat_h": bool(concat_h),
        "node_share": bool(node_share),
        "adj_message_mode": adj_message_mode,
        "adj_loss_mode": adj_loss_mode,
        "adj_sigmoid_tau": float(adj_sigmoid_tau),
    }
    model = HBCL(**model_kwargs).to(device_obj)
    if init_checkpoint is not None:
        load_legacy_checkpoint(model, init_checkpoint, device_obj)
    assignment = S_m.to(device_obj)
    train_data = train_data.to(device_obj)
    validation_data = validation_data.to(device_obj)
    test_data = test_data.to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_reported_scheduler(optimizer, epochs)
    checkpoint_path = Path(checkpoint_dir) / "HBCL.pt"
    summary_path = Path(checkpoint_dir) / "training_summary.json"
    training_config = {
        "protocol": "static",
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "input_step": int(input_step),
        "pred_step": int(pred_step),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "grad_clip": grad_clip,
        "lambda_sparse": float(lambda_sparse),
        "lambda_entropy": float(lambda_entropy),
        "lambda_diversity": float(lambda_diversity),
        "sparsity_type": sparsity_type,
        "selection_metric": selection_metric,
        "scheduler": {
            "type": "MultiStepLR",
            "milestones": [int(epochs * 0.5), int(epochs * 0.7)],
            "gamma": 0.5,
        },
        "adj_sigmoid_tau_end": adj_sigmoid_tau_end,
        "adj_sigmoid_tau_warmup": int(adj_sigmoid_tau_warmup),
        "validation_graph_stability_weight": float(validation_graph_stability_weight),
    }
    resolved = (
        _json_safe_mapping(resolved_config)
        if resolved_config is not None
        else _resolved_config(
            dataset_id=dataset_id,
            behavior_mode=mode,
            seed=seed,
            model=model_kwargs,
            training=training_config,
            teacher=teacher_meta,
        )
    )
    _require_resolved_config(resolved)
    history: list[dict[str, Any]] = []
    best_epoch = -1
    validation_graph_reference = estimate_static_graph_from_model(
        model,
        validation_data,
        assignment,
        batch_size,
        input_step,
        pred_step,
        device_obj,
    ).detach()

    for epoch in range(1, epochs + 1):
        model.set_adj_sigmoid_tau(
            scheduled_adj_sigmoid_tau(
                epoch,
                epochs,
                adj_sigmoid_tau,
                adj_sigmoid_tau_end,
                adj_sigmoid_tau_warmup,
            )
        )
        model.train()
        train_losses: list[float] = []
        for x, y in simple_batch_generator(
            train_data,
            batch_size,
            input_step,
            pred_step,
            seed=seed + epoch,
        ):
            optimizer.zero_grad()
            loss, _ = _loss_terms(
                model,
                x,
                y,
                assignment,
                training_path="static",
                lambda_sparse=lambda_sparse,
                lambda_entropy=lambda_entropy,
                lambda_diversity=lambda_diversity,
                sparsity_type=sparsity_type,
                behavior_mode=mode,
                teacher_A=teacher_A,
                lambda_teacher_node=lambda_teacher_node,
                lambda_teacher_hier=lambda_teacher_hier,
            )
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_losses.append(float(loss.detach()))
        if not train_losses:
            raise ValueError("training data produced no prediction windows")

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for x, y in simple_batch_generator(
                validation_data,
                batch_size,
                input_step,
                pred_step,
                shuffle=False,
            ):
                loss, _ = _loss_terms(
                    model,
                    x,
                    y,
                    assignment,
                    training_path="static",
                    lambda_sparse=lambda_sparse,
                    lambda_entropy=lambda_entropy,
                    lambda_diversity=lambda_diversity,
                    sparsity_type=sparsity_type,
                    behavior_mode=mode,
                    teacher_A=teacher_A,
                    lambda_teacher_node=lambda_teacher_node,
                    lambda_teacher_hier=lambda_teacher_hier,
                )
                val_losses.append(float(loss))
        if not val_losses:
            raise ValueError("validation data produced no prediction windows")
        current_validation_graph = estimate_static_graph_from_model(
            model,
            validation_data,
            assignment,
            batch_size,
            input_step,
            pred_step,
            device_obj,
        ).detach()
        val_proxy, val_graph_stability = validation_proxy(
            float(np.mean(val_losses)),
            current_validation_graph,
            validation_graph_reference,
            graph_stability_weight=validation_graph_stability_weight,
        )
        validation_graph_reference = current_validation_graph
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "val_proxy": val_proxy,
            "val_graph_stability": val_graph_stability,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "adj_sigmoid_tau": float(model.adj_sigmoid_tau),
        }
        history.append(row)
        selected = select_best_validation_row(
            history, selection_metric=selection_metric
        )
        if int(selected["epoch"]) == epoch:
            best_epoch = epoch
            save_training_checkpoint(
                model,
                checkpoint_path,
                epoch=epoch,
                total_epochs=epochs,
                selection_metric=selection_metric,
                validation_value=float(row[selection_metric]),
                resolved_config=resolved,
                optimizer=optimizer,
                scheduler=scheduler,
            )
        scheduler.step()

    restore_training_checkpoint(model, checkpoint_path, device=device_obj)
    graph = (
        estimate_static_graph_from_model(
            model,
            test_data,
            assignment,
            batch_size,
            input_step,
            pred_step,
            device_obj,
        )
        .detach()
        .cpu()
    )
    post_metrics = graph_eval_metrics(adj_true, graph) if adj_true is not None else None
    summary: dict[str, Any] = {
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "selection_source": "validation_only",
        "evaluation_split": "test",
        "behavior_mode": mode.value,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "validation_proxy": {
            "formula": "val_loss + weight * val_graph_stability_mse",
            "graph_source": "validation_only",
            "weight": float(validation_graph_stability_weight),
        },
        "resolved_config": resolved,
    }
    if post_metrics is not None:
        summary["post_selection_test_metrics"] = post_metrics
    save_json(summary, summary_path)
    return TrainingResult(
        model=model,
        graph=graph,
        checkpoint_path=checkpoint_path,
        summary_path=summary_path,
        history=history,
        best_epoch=best_epoch,
        selection_metric=selection_metric,
        post_selection_test_metrics=post_metrics,
        evaluation_split="test",
    )


def _loader_batch(batch: Any, device: torch.device) -> torch.Tensor:
    value = batch[0] if isinstance(batch, (tuple, list)) else batch
    value = value.to(device)
    if value.ndim != 4 or value.size(2) < 2:
        raise ValueError("dynamic batches must be [B,N,T,F] with T >= 2")
    return value


def _dynamic_epoch(
    model: HBCL,
    loader: Any,
    assignment: torch.Tensor,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    kwargs: dict[str, Any],
    grad_clip: float | None,
) -> float:
    losses: list[float] = []
    model.train(optimizer is not None)
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()
    with context:
        for batch in loader:
            sequence = _loader_batch(batch, device)
            if optimizer is not None:
                optimizer.zero_grad()
            loss, _ = _loss_terms(
                model,
                sequence[:, :, :-1, :],
                sequence[:, :, 1:, :],
                assignment,
                training_path="dynamic",
                **kwargs,
            )
            if optimizer is not None:
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            losses.append(float(loss.detach()))
    if not losses:
        raise ValueError("data loader produced no batches")
    return float(np.mean(losses))


def fit_dynamic_causal(
    train_loader: Any,
    validation_loader: Any,
    test_loader: Any,
    S_m: torch.Tensor,
    in_dim: int,
    hid_dim: int,
    num_nodes: int,
    num_regions: int,
    *,
    checkpoint_dir: str | Path,
    dataset_id: str,
    device: str | torch.device = "cpu",
    seed: int = 620,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    grad_clip: float | None = 5.0,
    lambda_sparse: float = 1e-3,
    lambda_entropy: float = 0.0,
    lambda_diversity: float = 0.0,
    sparsity_type: str = "l1",
    selection_metric: str = "val_loss",
    behavior_mode: BehaviorMode | str = BehaviorMode.REPORTED_EXPERIMENT,
    adj_true: np.ndarray | torch.Tensor | None = None,
    teacher_A: np.ndarray | torch.Tensor | None = None,
    teacher_provenance: str | Mapping[str, Any] | None = None,
    lambda_teacher_node: float = 0.0,
    lambda_teacher_hier: float = 0.0,
    do_prob: float = 0.0,
    concat_h: bool = False,
    node_share: bool = False,
    adj_message_mode: str = "row_norm",
    adj_loss_mode: str = "raw",
    adj_sigmoid_tau: float = 1.0,
    adj_sigmoid_tau_end: float | None = None,
    adj_sigmoid_tau_warmup: int = 0,
    validation_graph_stability_weight: float = 1.0,
    init_checkpoint: str | Path | Mapping[str, Any] | None = None,
    checkpoint_every: int = 0,
    checkpoint_prefix: str = "checkpoint_epoch",
    resolved_config: Mapping[str, Any] | None = None,
) -> TrainingResult:
    _validate_fit_inputs(train_loader, validation_loader, test_loader, epochs)
    mode = BehaviorMode(behavior_mode)
    teacher_meta = _teacher_provenance(teacher_A, teacher_provenance)
    device_obj = torch.device(device)
    set_random_seed(seed)
    model_kwargs = {
        "in_dim": int(in_dim),
        "hid_dim": int(hid_dim),
        "num_nodes": int(num_nodes),
        "num_regions": int(num_regions),
        "do_prob": float(do_prob),
        "concat_h": bool(concat_h),
        "node_share": bool(node_share),
        "adj_message_mode": adj_message_mode,
        "adj_loss_mode": adj_loss_mode,
        "adj_sigmoid_tau": float(adj_sigmoid_tau),
    }
    model = HBCL(**model_kwargs).to(device_obj)
    if init_checkpoint is not None:
        load_legacy_checkpoint(model, init_checkpoint, device_obj)
    assignment = S_m.to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_reported_scheduler(optimizer, epochs)
    checkpoint_root = Path(checkpoint_dir)
    checkpoint_path = checkpoint_root / "dynamic.pt"
    summary_path = checkpoint_root / "dynamic_training_summary.json"
    training_config = {
        "protocol": "dynamic",
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "grad_clip": grad_clip,
        "lambda_sparse": float(lambda_sparse),
        "lambda_entropy": float(lambda_entropy),
        "lambda_diversity": float(lambda_diversity),
        "sparsity_type": sparsity_type,
        "selection_metric": selection_metric,
        "scheduler": {
            "type": "MultiStepLR",
            "milestones": [int(epochs * 0.5), int(epochs * 0.7)],
            "gamma": 0.5,
        },
        "adj_sigmoid_tau_end": adj_sigmoid_tau_end,
        "adj_sigmoid_tau_warmup": int(adj_sigmoid_tau_warmup),
        "validation_graph_stability_weight": float(validation_graph_stability_weight),
        "checkpoint_every": int(checkpoint_every),
        "checkpoint_prefix": checkpoint_prefix,
    }
    resolved = (
        _json_safe_mapping(resolved_config)
        if resolved_config is not None
        else _resolved_config(
            dataset_id=dataset_id,
            behavior_mode=mode,
            seed=seed,
            model=model_kwargs,
            training=training_config,
            teacher=teacher_meta,
        )
    )
    _require_resolved_config(resolved)
    history: list[dict[str, Any]] = []
    best_epoch = -1
    loss_kwargs = {
        "lambda_sparse": lambda_sparse,
        "lambda_entropy": lambda_entropy,
        "lambda_diversity": lambda_diversity,
        "sparsity_type": sparsity_type,
        "behavior_mode": mode,
        "teacher_A": teacher_A,
        "lambda_teacher_node": lambda_teacher_node,
        "lambda_teacher_hier": lambda_teacher_hier,
    }
    validation_graph_reference = estimate_dynamic_graph_from_model(
        model, validation_loader, assignment, device_obj
    ).detach()
    for epoch in range(1, epochs + 1):
        model.set_adj_sigmoid_tau(
            scheduled_adj_sigmoid_tau(
                epoch,
                epochs,
                adj_sigmoid_tau,
                adj_sigmoid_tau_end,
                adj_sigmoid_tau_warmup,
            )
        )
        row = {
            "epoch": epoch,
            "train_loss": _dynamic_epoch(
                model,
                train_loader,
                assignment,
                device_obj,
                optimizer,
                loss_kwargs,
                grad_clip,
            ),
            "val_loss": _dynamic_epoch(
                model,
                validation_loader,
                assignment,
                device_obj,
                None,
                loss_kwargs,
                grad_clip,
            ),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "adj_sigmoid_tau": float(model.adj_sigmoid_tau),
        }
        current_validation_graph = estimate_dynamic_graph_from_model(
            model, validation_loader, assignment, device_obj
        ).detach()
        row["val_proxy"], row["val_graph_stability"] = validation_proxy(
            row["val_loss"],
            current_validation_graph,
            validation_graph_reference,
            graph_stability_weight=validation_graph_stability_weight,
        )
        validation_graph_reference = current_validation_graph
        history.append(row)
        selected = select_best_validation_row(
            history, selection_metric=selection_metric
        )
        if int(selected["epoch"]) == epoch:
            best_epoch = epoch
            save_training_checkpoint(
                model,
                checkpoint_path,
                epoch=epoch,
                total_epochs=epochs,
                selection_metric=selection_metric,
                validation_value=float(row[selection_metric]),
                resolved_config=resolved,
                optimizer=optimizer,
                scheduler=scheduler,
            )
        if checkpoint_every and (epoch % checkpoint_every == 0 or epoch == epochs):
            save_training_checkpoint(
                model,
                checkpoint_root / f"{checkpoint_prefix}_{epoch:04d}.pt",
                epoch=epoch,
                total_epochs=epochs,
                selection_metric=selection_metric,
                validation_value=float(row[selection_metric]),
                resolved_config=resolved,
                checkpoint_kind="periodic",
                optimizer=optimizer,
                scheduler=scheduler,
            )
        scheduler.step()

    restore_training_checkpoint(model, checkpoint_path, device=device_obj)
    graph = (
        estimate_dynamic_graph_from_model(model, test_loader, assignment, device_obj)
        .detach()
        .cpu()
    )
    post_metrics = graph_eval_metrics(adj_true, graph) if adj_true is not None else None
    summary: dict[str, Any] = {
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "selection_source": "validation_only",
        "evaluation_split": "test",
        "behavior_mode": mode.value,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "validation_proxy": {
            "formula": "val_loss + weight * val_graph_stability_mse",
            "graph_source": "validation_only",
            "weight": float(validation_graph_stability_weight),
        },
        "resolved_config": resolved,
    }
    if post_metrics is not None:
        summary["post_selection_test_metrics"] = post_metrics
    save_json(summary, summary_path)
    return TrainingResult(
        model=model,
        graph=graph,
        checkpoint_path=checkpoint_path,
        summary_path=summary_path,
        history=history,
        best_epoch=best_epoch,
        selection_metric=selection_metric,
        post_selection_test_metrics=post_metrics,
        evaluation_split="test",
    )


def train_static_causal(
    data: torch.Tensor,
    S_m: torch.Tensor,
    in_dim: int,
    hid_dim: int,
    num_nodes: int,
    num_regions: int,
    save_folder: str | Path,
    *,
    validation_data: torch.Tensor,
    test_data: torch.Tensor,
    return_result: bool = False,
    **kwargs: Any,
) -> TrainingResult | tuple[HBCL, torch.Tensor]:
    result = fit_static_causal(
        data,
        validation_data,
        test_data,
        S_m,
        in_dim,
        hid_dim,
        num_nodes,
        num_regions,
        checkpoint_dir=save_folder,
        **kwargs,
    )
    return result if return_result else (result.model, result.graph)


def train_dynamic_causal(
    data_loader: Any,
    S_m: torch.Tensor,
    in_dim: int,
    hid_dim: int,
    num_nodes: int,
    num_regions: int,
    save_folder: str | Path,
    *,
    validation_loader: Any,
    test_loader: Any,
    return_result: bool = False,
    **kwargs: Any,
) -> TrainingResult | tuple[HBCL, torch.Tensor]:
    result = fit_dynamic_causal(
        data_loader,
        validation_loader,
        test_loader,
        S_m,
        in_dim,
        hid_dim,
        num_nodes,
        num_regions,
        checkpoint_dir=save_folder,
        **kwargs,
    )
    return result if return_result else (result.model, result.graph)


__all__ = [
    "CHECKPOINT_FORMAT",
    "TrainingResult",
    "assert_checkpoint_matches_config",
    "build_reported_scheduler",
    "fit_static_causal",
    "fit_dynamic_causal",
    "restore_training_checkpoint",
    "save_training_checkpoint",
    "select_best_validation_row",
    "validation_proxy",
    "train_static_causal",
    "train_dynamic_causal",
]
