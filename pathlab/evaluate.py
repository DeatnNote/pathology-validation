"""Metrics.

Balanced accuracy is the headline rather than accuracy, because the nine classes are not equally frequent and
background is trivial: a model can look good on accuracy while being useless on the class that matters
(TUM, tumour epithelium). Per-class recall is reported alongside for the same reason, and the report always
shows tumour recall explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)

from .data import CLASSES


@torch.no_grad()
def predict(model, dl, device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, probabilities)."""
    model.eval().to(device)
    ys, ps = [], []
    for x, y in dl:
        logits = model(x.to(device))
        ps.append(torch.softmax(logits, dim=1).cpu().numpy())
        ys.append(y.numpy())
    if not ys:
        raise ValueError("empty dataloader")
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    return y, p.argmax(1), p


def metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None,
            classes: list[str] | None = None) -> dict:
    classes = classes or CLASSES
    n = len(classes)
    out = {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    present = sorted(set(y_true.tolist()))
    if proba is not None and len(present) > 1:
        try:
            # restrict to classes actually present, renormalised, else roc_auc_score refuses
            sub = proba[:, present]
            sub = sub / np.clip(sub.sum(1, keepdims=True), 1e-12, None)
            remap = {c: i for i, c in enumerate(present)}
            out["macro_auc_ovr"] = float(roc_auc_score(
                np.array([remap[v] for v in y_true]), sub, multi_class="ovr", average="macro"))
        except ValueError:
            out["macro_auc_ovr"] = float("nan")
    rec = {}
    for i, c in enumerate(classes):
        mask = y_true == i
        rec[c] = float((y_pred[mask] == i).mean()) if mask.any() else float("nan")
    out["recall_per_class"] = rec
    out["tumour_recall"] = rec.get("TUM", float("nan"))
    out["classes_present_in_truth"] = [classes[i] for i in present]
    return out


def confusion(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str] | None = None) -> pd.DataFrame:
    classes = classes or CLASSES
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    return pd.DataFrame(cm, index=[f"true {c}" for c in classes], columns=[f"pred {c}" for c in classes])


def worst_confusions(y_true: np.ndarray, y_pred: np.ndarray, k: int = 5,
                     classes: list[str] | None = None) -> pd.DataFrame:
    """The k most frequent specific mistakes. More useful to a pathologist than any aggregate."""
    classes = classes or CLASSES
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    np.fill_diagonal(cm, 0)
    rows = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                rows.append({"true": classes[i], "predicted": classes[j], "count": int(cm[i, j])})
    if not rows:
        return pd.DataFrame(columns=["true", "predicted", "count", "share_of_class"])
    df = pd.DataFrame(rows).sort_values("count", ascending=False).head(k).reset_index(drop=True)
    totals = pd.Series(np.bincount(y_true, minlength=len(classes)), index=classes)
    df["share_of_class"] = [round(r["count"] / max(1, totals[r["true"]]), 4) for _, r in df.iterrows()]
    return df


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, stat=balanced_accuracy_score,
                 n_boot: int = 500, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval, so a difference between two models can be read as real or not."""
    import warnings
    rng = np.random.default_rng(seed)
    vals = []
    with warnings.catch_warnings():
        # A resample can omit a class that the model still predicts; sklearn warns, and it is expected here.
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        for _ in range(n_boot):
            idx = rng.integers(0, len(y_true), len(y_true))
            if len(set(y_true[idx].tolist())) < 2:
                continue
            vals.append(stat(y_true[idx], y_pred[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))
