"""Stress tests: the part of this project that is actually the point.

A number on a clean held-out set says how the model does when nothing has changed. Nothing ever does not
change. Slides get stained by a different lab, scanned on a different scanner, compressed by a different
viewer, cut slightly thicker. Each function here is one of those, applied to the image the model sees, and the
report expresses every one as degradation from the clean cohort number rather than as an absolute.

Two of these are not simulations at all:
  - `REAL_STAIN_SHIFT` is a note, not a function: the honest stain test is to train on NCT-CRC-HE-100K and test
    on NCT-CRC-HE-100K-NONORM, the same patches without stain normalisation. The CLI does that directly.
  - the cohort test is the split itself (CRC-VAL-HE-7K, different patients), handled in data.py.

The rest are synthetic corruptions and are labelled as such wherever they appear.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

REAL_STAIN_SHIFT = ("The real stain test is train-on-normalised / test-on-unnormalised using Kather's own "
                    "NONORM archive, not a colour jitter. Run it with --stain-test.")


def identity(a: np.ndarray) -> np.ndarray:
    return a


def stain_jitter(strength: float = 0.15, seed: int | None = None):
    """Per-image multiplicative colour shift, standing in for a different lab's H&E.

    Crude next to real stain normalisation, but it is the cheap screen: a model that collapses under this will
    certainly collapse on a different scanner.
    """
    def f(a: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(seed)
        gain = 1 + rng.normal(0, strength, 3).astype(np.float32)
        bias = rng.normal(0, strength / 3, 3).astype(np.float32)
        return np.clip(a * gain[None, None, :] + bias[None, None, :], 0, 1)
    return f


def hue_rotate(degrees: float = 20.0):
    """Rotate hue in HSV. A systematic cast, as from a miscalibrated scanner, rather than per-image noise."""
    def f(a: np.ndarray) -> np.ndarray:
        import colorsys
        hsv = np.array(Image.fromarray((a * 255).astype(np.uint8)).convert("HSV"), np.float32)
        hsv[..., 0] = (hsv[..., 0] + degrees / 360.0 * 255.0) % 255.0
        out = Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")
        return np.asarray(out, np.float32) / 255.0
    return f


def blur(sigma: float = 1.5):
    """Out-of-focus tissue, which is extremely common on real scans."""
    from PIL import ImageFilter

    def f(a: np.ndarray) -> np.ndarray:
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)), np.float32) / 255.0
    return f


def jpeg(quality: int = 30):
    """Lossy compression, as applied by slide viewers and by anyone emailing a region of interest."""
    import io

    def f(a: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(buf, "JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as im:
            return np.asarray(im.convert("RGB"), np.float32) / 255.0
    return f


def downscale(factor: float = 2.0):
    """Scan at a lower magnification and upsample back: loses the nuclear detail the label depends on."""
    def f(a: np.ndarray) -> np.ndarray:
        h, w = a.shape[:2]
        small = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize(
            (max(1, int(w / factor)), max(1, int(h / factor))), Image.BILINEAR)
        return np.asarray(small.resize((w, h), Image.BILINEAR), np.float32) / 255.0
    return f


def brightness(scale: float = 1.3):
    """Under- or over-exposed scan."""
    def f(a: np.ndarray) -> np.ndarray:
        return np.clip(a * scale, 0, 1)
    return f


def gaussian_noise(sigma: float = 0.05, seed: int | None = None):
    def f(a: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return np.clip(a + rng.normal(0, sigma, a.shape).astype(np.float32), 0, 1)
    return f


def suite(seed: int = 0) -> dict:
    """The corruptions the report runs, from mildest to harshest within each family."""
    return {
        "clean": identity,
        "stain jitter (mild, synthetic)": stain_jitter(0.10, seed),
        "stain jitter (strong, synthetic)": stain_jitter(0.25, seed),
        "hue rotate 20deg (synthetic)": hue_rotate(20),
        "brightness x1.3 (synthetic)": brightness(1.3),
        "blur sigma 1.0 (synthetic)": blur(1.0),
        "blur sigma 2.5 (synthetic)": blur(2.5),
        "JPEG q50 (synthetic)": jpeg(50),
        "JPEG q20 (synthetic)": jpeg(20),
        "half magnification (synthetic)": downscale(2.0),
        "gaussian noise 0.05 (synthetic)": gaussian_noise(0.05, seed),
    }


def is_synthetic(name: str) -> bool:
    """Every corruption name carries its own provenance, so a results table cannot lose it."""
    return "synthetic" in name
