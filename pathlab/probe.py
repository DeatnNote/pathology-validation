"""Frozen encoder + linear probe.

This is how computational pathology actually uses a foundation model: run the encoder once, cache the
embeddings, fit something cheap on top. No gradient ever reaches the encoder, so the embeddings for a given
dataset and encoder are computed once and reused across every probe and every stress test.

The question the probe answers is not "is the foundation model good". It is "does paying for it beat
fine-tuning a ResNet on the same held-out cohort", which is a different and much less flattering question.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import datasets as ds


@torch.no_grad()
def embed(enc, frame: pd.DataFrame, images=None, size: int = 224, batch_size: int = 32,
          device: str = "cpu", workers: int = 0) -> np.ndarray:
    """Run the frozen encoder over a set of patches and return the embedding matrix."""
    enc = enc.eval().to(device)
    dl = ds.loader(frame, images, size=size, batch_size=batch_size, workers=workers)
    out = []
    for x, _ in dl:
        feats = enc(x.to(device))
        if feats.ndim > 2:                                  # some backbones return tokens or feature maps
            feats = feats.mean(dim=tuple(range(1, feats.ndim - 1))) if feats.shape[-1] != feats.shape[1] \
                else feats.flatten(1).mean(1, keepdim=True)
        out.append(feats.detach().cpu().numpy())
    if not out:
        raise ValueError("empty dataloader")
    return np.concatenate(out).astype(np.float32)


def cache_path(root: Path, tag: str) -> Path:
    return Path(root) / "cache" / f"emb_{tag}.npz"


def embed_cached(enc, frame: pd.DataFrame, tag: str, root: Path, images=None, **kw) -> np.ndarray:
    """Embeddings, computed once per (encoder, dataset) and cached to disk.

    The cache key includes the number of rows and a hash of the paths, so a changed split invalidates it
    instead of silently reusing embeddings for different patches.
    """
    import hashlib
    key = hashlib.sha1(("|".join(map(str, frame.path.tolist()))).encode()).hexdigest()[:12]
    p = cache_path(root, f"{tag}_{len(frame)}_{key}")
    if p.exists():
        return np.load(p)["x"]
    x = embed(enc, frame, images=images, **kw)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, x=x)
    return x


def fit_probe(x_train: np.ndarray, y_train: np.ndarray, C: float = 1.0, seed: int = 0,
              max_iter: int = 2000):
    """Multinomial logistic regression on standardised embeddings, class-balanced.

    Returns (pipeline-ish tuple of (scaler, model)). Kept as two objects rather than a Pipeline so the scaler
    can be reused on corrupted embeddings without refitting -- fitting the scaler on corrupted data would
    quietly absorb part of the corruption and understate the damage.
    """
    scaler = StandardScaler().fit(x_train)
    # NB: no multi_class= argument. scikit-learn removed it in 1.7 and multinomial is now the default for
    # multiclass problems; passing it raises TypeError on 1.9+.
    clf = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced", random_state=seed)
    clf.fit(scaler.transform(x_train), y_train)
    return scaler, clf


def probe_predict(scaler, clf, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = scaler.transform(x)
    proba = clf.predict_proba(z)
    full = np.zeros((len(x), 9), np.float32)
    for j, c in enumerate(clf.classes_):
        full[:, int(c)] = proba[:, j]
    return full.argmax(1), full


def sweep_C(x_train, y_train, x_val, y_val, grid=(0.01, 0.1, 1.0, 10.0), seed: int = 0) -> pd.DataFrame:
    """Pick the probe's regularisation on validation, not on test."""
    from sklearn.metrics import balanced_accuracy_score
    rows = []
    for C in grid:
        scaler, clf = fit_probe(x_train, y_train, C=C, seed=seed)
        pred, _ = probe_predict(scaler, clf, x_val)
        rows.append({"C": C, "val_balanced_accuracy": float(balanced_accuracy_score(y_val, pred))})
    return pd.DataFrame(rows).sort_values("val_balanced_accuracy", ascending=False).reset_index(drop=True)
