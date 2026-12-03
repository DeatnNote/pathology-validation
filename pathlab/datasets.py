"""PyTorch dataset and the normalisation shared by every model.

One class handles both real files on disk and stand-in arrays held in memory, so the stand-in run exercises
exactly the same code path as the real one rather than a parallel toy version of it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PatchDataset(Dataset):
    """Patches, either read from disk (`frame` with a 'path' column) or taken from `images`.

    `corrupt` is a callable applied to the HWC float array in [0,1] BEFORE normalisation. That is where the
    stress tests go in, so a corruption is applied to the image a model would actually see.
    """

    def __init__(self, frame: pd.DataFrame, images: np.ndarray | None = None, size: int = 224,
                 train: bool = False, corrupt=None, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.frame = frame.reset_index(drop=True)
        self.images = images
        self.size = size
        self.train = train
        self.corrupt = corrupt
        self.mean = np.asarray(mean, np.float32)
        self.std = np.asarray(std, np.float32)

    def __len__(self) -> int:
        return len(self.frame)

    def _load(self, i: int) -> np.ndarray:
        if self.images is not None:
            arr = np.asarray(self.images[i], np.float32)
        else:
            with Image.open(self.frame.path.iloc[i]) as im:
                arr = np.asarray(im.convert("RGB"), np.float32) / 255.0
        if arr.shape[0] != self.size or arr.shape[1] != self.size:
            with Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)) as im:
                arr = np.asarray(im.resize((self.size, self.size), Image.BILINEAR), np.float32) / 255.0
        return arr

    def __getitem__(self, i: int):
        arr = self._load(i)
        if self.train:                                    # flips and 90-degree rotations only: a histology
            k = np.random.randint(4)                      # patch has no canonical orientation, so these are
            if k:                                         # label-preserving in a way that crops and shears
                arr = np.rot90(arr, k).copy()             # are not
            if np.random.rand() < 0.5:
                arr = arr[:, ::-1].copy()
        if self.corrupt is not None:
            arr = self.corrupt(arr)
        arr = (np.clip(arr, 0, 1) - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        return x.float(), int(self.frame.y.iloc[i])


def loader(frame: pd.DataFrame, images=None, size: int = 224, train: bool = False, corrupt=None,
           batch_size: int = 32, workers: int = 0, seed: int | None = None) -> DataLoader:
    ds = PatchDataset(frame, images, size=size, train=train, corrupt=corrupt)
    g = None
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers,
                      drop_last=False, generator=g)


def class_weights(frame: pd.DataFrame, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights. The nine classes are not balanced and background is easy."""
    counts = np.bincount(frame.y.to_numpy(), minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)         # cudnn determinism is not worth the slowdown on CPU
