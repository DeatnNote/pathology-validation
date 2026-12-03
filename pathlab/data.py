"""Datasets for the lab.

Two sources, and the distinction matters for every number this project reports:

REAL (you download these; see README):
  NCT-CRC-HE-100K       100,000 stain-normalised colorectal histology patches, 224x224, 9 tissue classes
  NCT-CRC-HE-100K-NONORM  the same 100,000 patches WITHOUT stain normalisation
  CRC-VAL-HE-7K         7,180 patches from 50 DIFFERENT patients -- the honest test set
  Kather et al. 2018, Zenodo record 1214456, CC BY 4.0.

STAND-IN (generated here, by `synthetic_cohort`):
  Procedural texture patches with a class-correlated signal. They exist ONLY so the pipeline can be run and
  tested end to end without the real data. Any number produced from them is labelled "stand-in" everywhere it
  appears and means nothing about histology.

The cohort split is the point of this module. NCT-CRC-HE-100K's 100,000 patches come from only 86 slides, so
a random patch-level split puts patches from the same slide on both sides and leaks. `load_split` therefore
offers both, and the report compares them, because that gap is the finding.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# The nine tissue classes, in the order Kather et al. use.
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
CLASS_NAMES = {
    "ADI": "adipose", "BACK": "background", "DEB": "debris", "LYM": "lymphocytes",
    "MUC": "mucus", "MUS": "smooth muscle", "NORM": "normal colon mucosa",
    "STR": "cancer-associated stroma", "TUM": "colorectal adenocarcinoma epithelium",
}

ZENODO_RECORD = "1214456"
ARCHIVES = {
    "train_norm":  "NCT-CRC-HE-100K.zip",
    "train_nonorm": "NCT-CRC-HE-100K-NONORM.zip",
    "test_cohort": "CRC-VAL-HE-7K.zip",
}


# ---------------------------------------------------------------------------
# real data: locating what the user downloaded
# ---------------------------------------------------------------------------

def download_urls() -> dict[str, str]:
    """The Zenodo file URLs. Printed by the CLI; this workspace cannot reach Zenodo, so the user fetches them."""
    base = f"https://zenodo.org/records/{ZENODO_RECORD}/files"
    return {k: f"{base}/{v}?download=1" for k, v in ARCHIVES.items()}


def unpack(archive: Path, dest: Path) -> Path:
    """Extract one downloaded archive into data/. Safe against path traversal in the zip."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"refusing to extract outside dest: {member.filename}")
        z.extractall(dest)
    return dest


def _slide_id(path: Path) -> str:
    """Kather's filenames end in the source slide's TCGA-style id, e.g. ADI-TCGA-AAICEQFN.tif.

    That id is what makes an honest split possible: patches sharing it come from the same slide, and must not
    be split across train and test. If a filename does not carry one, fall back to a stable hash of the stem so
    the patch still lands on exactly one side rather than silently becoming its own 'slide'.
    """
    m = re.search(r"TCGA-[A-Z0-9]+", path.stem, re.IGNORECASE)
    if m:
        return m.group(0).upper()
    return "NOSLIDE-" + hashlib.sha1(path.stem.encode()).hexdigest()[:10]


def index_folder(root: Path) -> pd.DataFrame:
    """Walk a class-per-subfolder image tree into a dataframe of path, class, slide."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist -- download and unpack the data first (see README)")
    rows = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = cls_dir.name.upper()
        if label not in CLASSES:
            continue
        for img in sorted(cls_dir.rglob("*")):
            if img.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
                rows.append({"path": str(img), "label": label, "slide": _slide_id(img)})
    if not rows:
        raise FileNotFoundError(f"no images found under {root}")
    df = pd.DataFrame(rows)
    df["y"] = df.label.map({c: i for i, c in enumerate(CLASSES)})
    return df


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------

@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    kind: str                      # "cohort" or "random"
    note: str

    def sizes(self) -> dict:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def leaked_slides(self) -> set[str]:
        """Slides appearing in both train and test. Must be empty for an honest split."""
        return set(self.train.slide) & set(self.test.slide)

    def thin_test(self, min_slides: int = 3, min_per_class: int = 10) -> list[str]:
        """Reasons this split's test set is too small to support a number. Empty means it is fine.

        A grouped split on few slides can reduce the test set to a single slide, at which point every class is
        either entirely right or entirely wrong, the bootstrap interval collapses to zero width, and a
        meaningless figure is reported with more apparent confidence than a real one. A project about
        misleading validation has no business being quiet about its own.
        """
        notes = []
        n_slides = self.test.slide.nunique() if len(self.test) else 0
        if self.kind != "random" and n_slides < min_slides:
            notes.append(f"test set covers only {n_slides} slide(s); at least {min_slides} needed before "
                         f"a per-slide result means anything")
        if len(self.test):
            counts = self.test.label.value_counts()
            missing = sorted(set(CLASSES) - set(counts.index))
            if missing:
                notes.append(f"classes absent from the test set entirely: {', '.join(missing)}")
            thin = sorted(counts[counts < min_per_class].index)
            if thin:
                notes.append(f"fewer than {min_per_class} test patches for: {', '.join(thin)}")
        else:
            notes.append("test set is empty")
        return notes


def random_split(df: pd.DataFrame, seed: int = 0, frac=(0.7, 0.15, 0.15)) -> Split:
    """Patch-level random split. Included BECAUSE it leaks, so the report can show what that is worth."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_tr, n_va = int(frac[0] * len(df)), int((frac[0] + frac[1]) * len(df))
    d = df.iloc[idx].reset_index(drop=True)
    return Split(d.iloc[:n_tr], d.iloc[n_tr:n_va], d.iloc[n_va:], "random",
                 "patch-level random split: patches from one slide land on both sides")


def slide_split(df: pd.DataFrame, seed: int = 0, frac=(0.7, 0.15, 0.15)) -> Split:
    """Group split by slide, so no slide appears on two sides. The honest within-cohort split.

    Rounding down on a small number of slides empties a side: with 3 slides, int(0.7*3) and int(0.85*3) are
    both 2, so validation gets nothing and training silently proceeds with no early-stopping signal. Each of
    validation and test is therefore guaranteed at least one slide, and fewer than three slides is refused
    outright rather than returning a split that looks fine and is not.
    """
    slides = np.array(sorted(df.slide.unique()))
    if len(slides) < 3:
        raise ValueError(f"a grouped split needs at least 3 slides, got {len(slides)}: "
                         f"{sorted(slides)}. Use random_split only to demonstrate leakage, never to report.")
    rng = np.random.default_rng(seed)
    rng.shuffle(slides)
    n = len(slides)
    n_va = max(1, int(frac[1] * n))
    n_te = max(1, int(frac[2] * n))
    if n_va + n_te >= n:                              # leave at least one slide to train on
        n_va, n_te = 1, 1
    te = set(slides[:n_te])
    va = set(slides[n_te:n_te + n_va])
    tr = set(slides[n_te + n_va:])
    return Split(df[df.slide.isin(tr)].reset_index(drop=True),
                 df[df.slide.isin(va)].reset_index(drop=True),
                 df[df.slide.isin(te)].reset_index(drop=True),
                 "slide", "grouped by source slide: no slide appears in both train and test")


def cohort_split(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = 0, val_frac: float = 0.15,
                 train_name: str | None = None, test_name: str | None = None) -> Split:
    """Train on one cohort, test on an entirely separate cohort of different patients.

    This is the number that would mean anything in a clinic, and it is the one the report leads with.

    The cohort names go in the note rather than being hardcoded: writing "tested on CRC-VAL-HE-7K" into a run
    on stand-in patches puts a real dataset's name on a number that never touched it, which is the sort of
    claim that survives being copied into a slide deck.
    """
    rng = np.random.default_rng(seed)
    slides = np.array(sorted(train_df.slide.unique()))
    rng.shuffle(slides)
    n_va = max(1, int(val_frac * len(slides)))
    va = set(slides[:n_va])
    note = (f"trained on {train_name}, tested on {test_name} (separate patients)"
            if train_name and test_name else
            "trained on one cohort, tested on a separate cohort of different patients")
    return Split(train_df[~train_df.slide.isin(va)].reset_index(drop=True),
                 train_df[train_df.slide.isin(va)].reset_index(drop=True),
                 test_df.reset_index(drop=True), "cohort", note)


def subsample(df: pd.DataFrame, per_class: int, seed: int = 0) -> pd.DataFrame:
    """Cap patches per class. CPU training on 100,000 patches is not a weekend; 2,000 per class is."""
    if per_class <= 0:
        return df
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in df.groupby("label").groups.items():
        arr = np.asarray(idx)
        keep.append(arr if len(arr) <= per_class else rng.choice(arr, per_class, replace=False))
    return df.loc[np.concatenate(keep)].sort_index().reset_index(drop=True)


# ---------------------------------------------------------------------------
# stand-in data
# ---------------------------------------------------------------------------

def synthetic_cohort(n_per_class: int = 24, n_slides: int = 6, size: int = 64, seed: int = 0,
                     stain_shift: float = 0.0, slide_prefix: str = "SYN",
                     separability: float = 0.22) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate stand-in patches: procedural textures with a class-correlated signal.

    NOT histology. Each class gets its own texture scale, orientation and colour, and each slide gets its own
    small colour cast so a slide-grouped split is genuinely harder than a random one -- which is what makes the
    leak comparison testable without the real data. `stain_shift` recolours everything, standing in for the
    normalised-vs-unnormalised cohort difference.

    `slide_prefix` must differ between cohorts. A separate cohort means different patients, so if the test set
    reuses the training set's slide ids then `cohort_split` reports leakage that is an artefact of the
    generator rather than of the split -- which is exactly the kind of thing this project exists to catch.

    `separability` sets how far apart the class colours sit. It is deliberately generous: the stand-in run has
    to produce a classifier that actually works, or the stress tests and the split comparison have nothing to
    measure and the pipeline is only half exercised.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    imgs, rows = [], []
    slide_cast = rng.normal(0, 0.04, (n_slides, 3)).astype(np.float32)
    n_cls = len(CLASSES)
    for ci, cls in enumerate(CLASSES):
        freq = 0.10 + 0.07 * ci                      # class-specific texture scale
        theta = ci * np.pi / n_cls
        ang = 2 * np.pi * ci / n_cls                 # class colour, spread round the colour wheel
        base = np.array([0.55 + separability * np.cos(ang),
                         0.50 + separability * np.sin(ang),
                         0.60 + separability * np.cos(ang + 2.1)], np.float32)
        for k in range(n_per_class):
            sl = k % n_slides
            phase = rng.uniform(0, 2 * np.pi)
            u = xx * np.cos(theta) + yy * np.sin(theta)
            v = -xx * np.sin(theta) + yy * np.cos(theta)
            tex = (np.sin(freq * u + phase) * np.cos(freq * 1.3 * v + phase)).astype(np.float32)
            tex = (tex + 1) / 2
            img = base[None, None, :] * (0.70 + 0.30 * tex[:, :, None])
            img = img + slide_cast[sl][None, None, :] + rng.normal(0, 0.02, img.shape).astype(np.float32)
            if stain_shift:
                img = img * np.array([1 + stain_shift, 1 - 0.5 * stain_shift, 1 + 0.3 * stain_shift], np.float32)
            imgs.append(np.clip(img, 0, 1))
            slide = f"TCGA-{slide_prefix}{sl:03d}"
            rows.append({"path": f"synthetic-{slide_prefix.lower()}/{cls}/{cls}-{slide}-{k:04d}.png",
                         "label": cls, "slide": slide, "y": ci})
    return np.stack(imgs), pd.DataFrame(rows)


def write_synthetic_tree(dest: Path, n_per_class: int = 24, n_slides: int = 6, size: int = 64,
                         seed: int = 0, stain_shift: float = 0.0, slide_prefix: str = "SYN") -> Path:
    """Write stand-in patches to disk in the same class-per-subfolder layout as the real data."""
    from PIL import Image
    imgs, meta = synthetic_cohort(n_per_class, n_slides, size, seed, stain_shift, slide_prefix)
    dest = Path(dest)
    for arr, (_, r) in zip(imgs, meta.iterrows()):
        p = dest / r.label / Path(r.path).name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((arr * 255).astype(np.uint8)).save(p)
    (dest / "_STAND_IN_DATA.txt").write_text(
        "These are procedurally generated stand-in patches, not histology.\n"
        "They exist only so the pipeline can be run and tested without the real data.\n"
        f"seed={seed} n_per_class={n_per_class} n_slides={n_slides} size={size} "
        f"stain_shift={stain_shift} slide_prefix={slide_prefix}\n")
    return dest


def provenance(split: Split, real: bool) -> dict:
    """Recorded into every results file, so no number can be read without knowing where it came from."""
    return {"data": "real (NCT-CRC-HE / CRC-VAL-HE)" if real else "STAND-IN (generated, not histology)",
            "split_kind": split.kind, "split_note": split.note, "sizes": split.sizes(),
            "test_slides": int(split.test.slide.nunique()) if len(split.test) else 0,
            "slides_in_both_train_and_test": sorted(split.leaked_slides()),
            "test_set_warnings": split.thin_test()}


def save_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
