"""Assemble results into tables and figures.

Every table carries its provenance line. A results file that does not say whether it came from real histology
or from stand-in patches is worse than no results file, because somebody will quote it.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from .data import CLASS_NAMES, CLASSES                               # noqa: E402

BANNER_SYNTH = ("> **STAND-IN DATA.** Every number below was produced from procedurally generated patches, "
                "not histology. They verify that the pipeline runs; they say nothing about tissue "
                "classification. Replace by running on the real archives (see README).")
BANNER_REAL = ("> Real data: NCT-CRC-HE-100K (train) and CRC-VAL-HE-7K (test, 50 different patients), "
               "Kather et al. 2018, CC BY 4.0.")


def banner(real: bool) -> str:
    return BANNER_REAL if real else BANNER_SYNTH


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    rule = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def leak_table(results: dict) -> pd.DataFrame:
    """random vs slide-grouped vs separate-cohort, which is the project's headline comparison."""
    rows = []
    for kind in ("random", "slide", "cohort"):
        r = results.get(kind)
        if not r:
            continue
        rows.append({"split": kind, "what it means": r["note"], "n test": r["metrics"]["n"],
                     "balanced accuracy": r["metrics"]["balanced_accuracy"],
                     "macro F1": r["metrics"]["macro_f1"],
                     "tumour recall": r["metrics"]["tumour_recall"]})
    return pd.DataFrame(rows)


def stress_table(stress: dict, clean_key: str = "clean") -> pd.DataFrame:
    base = stress.get(clean_key, {}).get("balanced_accuracy", np.nan)
    rows = []
    for name, m in stress.items():
        ba = m.get("balanced_accuracy", np.nan)
        rows.append({"perturbation": name, "balanced accuracy": ba,
                     "change vs clean": (ba - base) if np.isfinite(base) else np.nan,
                     "tumour recall": m.get("tumour_recall", np.nan)})
    df = pd.DataFrame(rows)
    clean = df[df.perturbation == clean_key]
    rest = df[df.perturbation != clean_key].sort_values("balanced accuracy")
    return pd.concat([clean, rest]).reset_index(drop=True)


def model_table(models: dict) -> pd.DataFrame:
    rows = []
    for name, r in models.items():
        m = r["metrics"]
        rows.append({"model": name, "pretrained weights": r.get("pretrained", False),
                     "trainable params": r.get("trainable_params"),
                     "balanced accuracy": m["balanced_accuracy"], "macro F1": m["macro_f1"],
                     "tumour recall": m["tumour_recall"],
                     "95% CI (balanced acc)": r.get("ci_text", "")})
    return pd.DataFrame(rows).sort_values("balanced accuracy", ascending=False).reset_index(drop=True)


def plot_confusion(cm: pd.DataFrame, path: Path, title: str) -> Path:
    arr = cm.to_numpy(float)
    norm = arr / np.clip(arr.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if arr[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)
    return Path(path)


def plot_stress(df: pd.DataFrame, path: Path, title: str) -> Path:
    d = df.dropna(subset=["balanced accuracy"]).copy()
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * max(3, len(d)) + 1.2))
    colors = ["#2563EB" if p == "clean" else "#94A3B8" for p in d.perturbation]
    ax.barh(range(len(d)), d["balanced accuracy"], color=colors)
    ax.set_yticks(range(len(d)), d.perturbation, fontsize=8)
    ax.invert_yaxis()
    clean = d.loc[d.perturbation == "clean", "balanced accuracy"]
    if len(clean):
        ax.axvline(float(clean.iloc[0]), color="#2563EB", ls="--", lw=1, label="clean")
        ax.legend(fontsize=8)
    ax.set_xlabel("balanced accuracy"); ax.set_xlim(0, 1); ax.set_title(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)
    return Path(path)


def plot_split_comparison(df: pd.DataFrame, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = range(len(df))
    ax.bar(x, df["balanced accuracy"], color=["#DC2626", "#F59E0B", "#2563EB"][:len(df)])
    for i, v in enumerate(df["balanced accuracy"]):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(list(x), df.split, fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_ylabel("balanced accuracy"); ax.set_title(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)
    return Path(path)


def write_report(out: Path, real: bool, splits: dict | None = None, models: dict | None = None,
                 stress_results: dict | None = None, stain: dict | None = None,
                 encoder_name: str | None = None, extra: str = "") -> Path:
    parts = ["# Results", "", banner(real), ""]
    if splits:
        t = leak_table(splits)
        parts += ["## 1. What the split is worth", "",
                  "The same model and the same training recipe, evaluated three ways.", "",
                  md_table(t), ""]
        if {"random", "cohort"} <= set(splits):
            gap = (splits["random"]["metrics"]["balanced_accuracy"]
                   - splits["cohort"]["metrics"]["balanced_accuracy"])
            parts += [f"**A patch-level random split overstates balanced accuracy by {gap:.3f} "
                      f"against a separate cohort of different patients.**", ""]
        flagged = {k: v.get("warnings") or [] for k, v in splits.items() if v.get("warnings")}
        if flagged:
            parts += ["**Do not quote the rows below — their test sets are too small to support a number.**",
                      ""]
            for k, ws in flagged.items():
                for w in ws:
                    parts.append(f"- `{k}`: {w}")
            parts.append("")
    if models:
        parts += ["## 2. Models on the held-out cohort", "", md_table(model_table(models)), ""]
        if encoder_name:
            parts += [f"Frozen encoder: `{encoder_name}`.", ""]
    if stress_results:
        parts += ["## 3. Stress tests", "",
                  "Each row is the same trained model on the same held-out patches, perturbed before the "
                  "model sees them. Synthetic corruptions are marked.", ""]
        for model_name, st in stress_results.items():
            parts += [f"### {model_name}", "", md_table(stress_table(st)), ""]
    if stain:
        parts += ["## 4. Stain normalisation (real, not simulated)", "",
                  "Trained on the stain-normalised archive, tested on the same patches without stain "
                  "normalisation.", "", md_table(pd.DataFrame(stain)), ""]
    if extra:
        parts += [extra, ""]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    return out


def dump(obj, path: Path) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
    return Path(path)
