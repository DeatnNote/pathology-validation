"""Training loop, with MLflow tracking and early stopping on validation balanced accuracy.

Deliberately plain. The interesting part of this project is the evaluation, not the optimiser, and a
complicated training recipe would make the comparisons harder to trust rather than easier.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import datasets as ds
from . import evaluate as ev
from .data import CLASSES


@dataclass
class TrainConfig:
    epochs: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    size: int = 224
    patience: int = 3
    seed: int = 0
    workers: int = 0
    device: str = "cpu"
    class_weighted_loss: bool = True
    history: list = field(default_factory=list)


def train(model, split, images=None, cfg: TrainConfig | None = None, run_name: str = "run",
          mlflow_uri: str | None = None, tags: dict | None = None):
    """Fit `model` on split.train, early-stop on split.val. Returns (model, history, best_val).

    `images` is for the stand-in path, where patches live in memory. When given, it must be a dict with
    'train'/'val' arrays aligned to the split frames.
    """
    cfg = cfg or TrainConfig()
    ds.set_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)

    tr_imgs = images.get("train") if images else None
    va_imgs = images.get("val") if images else None
    dl_tr = ds.loader(split.train, tr_imgs, size=cfg.size, train=True, batch_size=cfg.batch_size,
                      workers=cfg.workers, seed=cfg.seed)
    dl_va = ds.loader(split.val, va_imgs, size=cfg.size, batch_size=cfg.batch_size, workers=cfg.workers)

    weight = ds.class_weights(split.train, len(CLASSES)).to(device) if cfg.class_weighted_loss else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    mlf = _mlflow(mlflow_uri)
    if mlf:
        mlf.start_run(run_name=run_name)
        mlf.log_params({"epochs": cfg.epochs, "lr": cfg.lr, "batch_size": cfg.batch_size,
                        "size": cfg.size, "seed": cfg.seed, "split_kind": split.kind,
                        "trainable_params": sum(p.numel() for p in params),
                        "pretrained": bool(getattr(model, "weights_are_pretrained", False))})
        for k, v in (tags or {}).items():
            mlf.set_tag(k, v)

    best, best_state, since = -1.0, None, 0
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        y_true, y_pred, proba = ev.predict(model, dl_va, cfg.device)
        m = ev.metrics(y_true, y_pred, proba)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "val_balanced_accuracy": m["balanced_accuracy"], "val_macro_f1": m["macro_f1"],
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        if mlf:
            mlf.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        if m["balanced_accuracy"] > best:
            best, since = m["balanced_accuracy"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if mlf:
        mlf.log_metric("best_val_balanced_accuracy", best)
        mlf.end_run()
    cfg.history = history
    return model, history, best


def _mlflow(uri: str | None):
    """MLflow if available and asked for, else None. Tracking must never be the reason a run fails."""
    if not uri:
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("pathology-validation-lab")
        return mlflow
    except Exception:                                  # pragma: no cover
        return None


def save(model, path: Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


def load_into(model, path: Path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["state_dict"])
    return model, blob.get("meta", {})
