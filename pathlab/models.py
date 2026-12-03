"""The three things being compared.

1. `SmallCNN`      -- trained from scratch. The "do I even need transfer learning" baseline.
2. `transfer_model`-- an ImageNet-pretrained backbone, fine-tuned. Generic transfer.
3. `encoder`       -- a frozen pathology self-supervised encoder, used only to produce embeddings, with a
                      linear probe on top (see probe.py). No gradients reach the encoder.

The comparison that matters is 3 vs 2: a pathology foundation model costs more to run and is harder to deploy,
so it has to earn that by beating generic ImageNet transfer on a held-out cohort, not on a random patch split.

On weights: timm fetches pretrained weights from Hugging Face. Where that host is unreachable (this project was
developed in a sandbox with no route to it), every model falls back to random initialisation and says so. A
random-init "pretrained" model is a code path check, never a result -- `weights_are_pretrained` records which
you got, and the report refuses to compare encoders when it is False.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn

# Non-gated pathology SSL encoders, in order of preference. UNI and Virchow are stronger but gated behind a
# licence acceptance on Hugging Face; set PATHLAB_ENCODER to use one once you have accepted it.
PATHOLOGY_ENCODERS = [
    "hf_hub:1aurent/vit_small_patch16_224.lunit_dino",   # Lunit DINO, pathology SSL
    "hf_hub:owkin/phikon",                                # Phikon, ViT-B on TCGA
    "vit_small_patch16_224",                              # generic ViT, last resort
]
IMAGENET_BACKBONE = "resnet18"


class SmallCNN(nn.Module):
    """Four conv blocks. Small enough to train on a CPU, big enough not to be a straw man."""

    def __init__(self, n_classes: int = 9, width: int = 32, in_ch: int = 3):
        super().__init__()
        chans = [in_ch, width, width * 2, width * 4, width * 4]
        blocks = []
        for a, b in zip(chans[:-1], chans[1:]):
            blocks += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                       nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.2), nn.Linear(chans[-1], n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def transfer_model(n_classes: int = 9, backbone: str = IMAGENET_BACKBONE,
                   pretrained: bool = True, freeze_features: bool = False):
    """An ImageNet backbone with a fresh classification head."""
    import timm
    model, ok = _try_create(backbone, pretrained, num_classes=n_classes)
    if freeze_features:
        for name, p in model.named_parameters():
            if not any(k in name for k in ("fc", "head", "classifier")):
                p.requires_grad = False
    model.weights_are_pretrained = ok
    return model


def encoder(name: str | None = None, pretrained: bool = True, img_size: int | None = None):
    """A frozen feature extractor. Returns (model, embedding_dim, name_used, input_size).

    Tries the pathology encoders in order and falls back through them, because which ones are reachable depends
    on the machine. Always put in eval mode with gradients off: this is a feature extractor, not a model being
    trained.

    `img_size` asks the encoder to take patches at that resolution. Vision transformers are built for one
    fixed size and will not silently accept another, so this is attempted and then abandoned: if the backbone
    refuses, the returned `input_size` is its native resolution and the caller resizes patches to match.
    Returning the size rather than assuming it is what keeps a 64-pixel stand-in run working against a
    224-pixel ViT.
    """
    candidates = [name] if name else PATHOLOGY_ENCODERS
    last_err = None
    for cand in candidates:
        model = ok = None
        in_size = img_size
        if img_size:
            try:
                model, ok = _try_create(cand, pretrained, num_classes=0, img_size=img_size)
            except Exception as e:
                last_err, model = e, None
        if model is None:
            try:
                model, ok = _try_create(cand, pretrained, num_classes=0)
                in_size = _native_size(model)
            except Exception as e:                   # pragma: no cover - depends on network
                last_err = e
                continue
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        model.weights_are_pretrained = ok
        try:
            dim = int(getattr(model, "num_features", 0)) or _probe_dim(model, in_size)
        except Exception as e:                       # the size we picked does not actually work
            last_err = e
            continue
        return model, dim, cand, in_size
    raise RuntimeError(f"could not construct any encoder from {candidates}: {last_err}")


def _native_size(model) -> int:
    """The resolution a backbone was built for, from its own pretrained config."""
    cfg = getattr(model, "pretrained_cfg", None) or {}
    size = cfg.get("input_size")
    if isinstance(size, (tuple, list)) and len(size) == 3:
        return int(size[-1])
    return 224


def _try_create(name: str, pretrained: bool, **kw):
    """Create a timm model, degrading to random init if the weights cannot be fetched.

    Returns (model, weights_are_pretrained).
    """
    import timm
    if pretrained:
        try:
            return timm.create_model(name, pretrained=True, **kw), True
        except Exception as e:
            warnings.warn(f"could not download pretrained weights for {name} ({type(e).__name__}); "
                          f"falling back to RANDOM INITIALISATION -- any result from this run is a code-path "
                          f"check, not a measurement", RuntimeWarning)
    return timm.create_model(name, pretrained=False, **kw), False


@torch.no_grad()
def _probe_dim(model, size: int = 224) -> int:
    out = model(torch.zeros(1, 3, size, size))
    return int(out.shape[-1])


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build(kind: str, n_classes: int = 9, pretrained: bool = True, **kw):
    """Factory used by the CLI. kind is 'scratch' or 'transfer'."""
    if kind == "scratch":
        m = SmallCNN(n_classes=n_classes, **kw)
        m.weights_are_pretrained = False             # by definition; not a warning
        m.trained_from_scratch = True
        return m
    if kind == "transfer":
        return transfer_model(n_classes=n_classes, pretrained=pretrained, **kw)
    raise ValueError(f"unknown model kind: {kind!r} (expected 'scratch' or 'transfer')")
