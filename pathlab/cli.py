"""Command line.

    python -m pathlab urls                 # the Zenodo URLs to download (this is the step you run)
    python -m pathlab synth                # write stand-in patches, for checking the pipeline runs
    python -m pathlab index  --root data/NCT-CRC-HE-100K
    python -m pathlab run    --quick       # whole study on stand-in data
    python -m pathlab run    --train-root data/NCT-CRC-HE-100K --test-root data/CRC-VAL-HE-7K
    python -m pathlab run    ... --stain-root data/NCT-CRC-HE-100K-NONORM
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import datasets as ds
from . import evaluate as ev
from . import models as M
from . import probe as P
from . import report as R
from . import stress as S
from .train import TrainConfig, train

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


# ---------------------------------------------------------------------------

def cmd_urls(_args) -> int:
    print("Download these three archives (Kather et al. 2018, Zenodo 1214456, CC BY 4.0), then unpack them\n"
          "into the data/ folder of this project:\n")
    for k, url in D.download_urls().items():
        print(f"  {k:13} {url}")
    print("\nTotal is roughly 11 GB. The 100K archives are the training cohorts; CRC-VAL-HE-7K is the\n"
          "held-out cohort of 50 different patients and is the only test number worth quoting.\n"
          "Unpack with:  python -m pathlab unpack --archive <file.zip>")
    return 0


def cmd_unpack(args) -> int:
    dest = D.unpack(Path(args.archive), Path(args.dest or D.DATA))
    print(f"unpacked into {dest}")
    return 0


def cmd_synth(args) -> int:
    for tag, shift in (("synthetic-train", 0.0), ("synthetic-test", 0.0), ("synthetic-nonorm", 0.35)):
        seed = {"synthetic-train": 0, "synthetic-test": 7, "synthetic-nonorm": 0}[tag]
        n = args.per_class if tag != "synthetic-test" else max(8, args.per_class // 2)
        p = D.write_synthetic_tree(D.DATA / tag, n_per_class=n, n_slides=args.slides,
                                   size=args.size, seed=seed, stain_shift=shift)
        print(f"wrote {tag} -> {p}")
    print("\nThese are NOT histology. See data/synthetic-*/_STAND_IN_DATA.txt")
    return 0


def cmd_index(args) -> int:
    df = D.index_folder(Path(args.root))
    print(f"{len(df)} patches, {df.slide.nunique()} slides, {df.label.nunique()} classes")
    print(df.groupby("label").agg(patches=("path", "size"), slides=("slide", "nunique")).to_string())
    return 0


def cmd_splitcheck(args) -> int:
    """Show, without training anything, that a random split puts the same slide on both sides."""
    df = D.index_folder(Path(args.root))
    rnd, grp = D.random_split(df, args.seed), D.slide_split(df, args.seed)
    print(f"patches {len(df)}, slides {df.slide.nunique()}")
    print(f"random split  : {len(rnd.leaked_slides())} slides appear in BOTH train and test")
    print(f"slide split   : {len(grp.leaked_slides())} slides appear in both")
    print("\nThat is the whole argument for the grouped split: with a random one, a model can memorise a\n"
          "slide's stain and scanner and score well on patches it has effectively already seen.")
    return 0


# ---------------------------------------------------------------------------

def _load_tree(root: Path, per_class: int, seed: int):
    df = D.index_folder(Path(root))
    return D.subsample(df, per_class, seed)


def _eval_frame(model, frame, images, size, bs, corrupt=None):
    dl = ds.loader(frame, images, size=size, batch_size=bs, corrupt=corrupt)
    y, pred, proba = ev.predict(model, dl)
    return y, pred, proba


def cmd_run(args) -> int:
    t_start = time.time()
    real = bool(args.train_root)
    RESULTS.mkdir(parents=True, exist_ok=True)
    size = args.size
    bs = args.batch_size

    # ---- data -------------------------------------------------------------
    if real:
        train_df = _load_tree(args.train_root, args.per_class, args.seed)
        test_df = _load_tree(args.test_root, args.per_class_test, args.seed) if args.test_root else None
        imgs_tr = imgs_te = None
    else:
        # Distinct slide prefixes: a separate cohort is separate patients, so reusing slide ids would make
        # cohort_split report leakage that came from the generator rather than from the split.
        tr_imgs, train_df = D.synthetic_cohort(args.per_class, args.slides, size, seed=0,
                                               slide_prefix="TRN")
        te_imgs, test_df = D.synthetic_cohort(max(8, args.per_class // 2), args.slides, size, seed=7,
                                              slide_prefix="VAL")
        imgs_tr, imgs_te = tr_imgs, te_imgs
        print(f"STAND-IN data: {len(train_df)} train patches, {len(test_df)} test patches "
              f"({size}x{size}). These are not histology.")

    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, batch_size=bs, size=size, seed=args.seed,
                      patience=args.patience, workers=args.workers)

    splits_out: dict = {}
    models_out: dict = {}
    stress_out: dict = {}

    # ---- 1. what the split is worth ---------------------------------------
    # Train the same architecture three ways and evaluate each on its own test set. The point is the gap.
    split_defs = []
    split_defs.append(("random", D.random_split(train_df, args.seed)))
    split_defs.append(("slide", D.slide_split(train_df, args.seed)))
    if test_df is not None:
        split_defs.append(("cohort", D.cohort_split(
            train_df, test_df, args.seed,
            train_name=Path(args.train_root).name if real else "stand-in cohort A",
            test_name=Path(args.test_root).name if real else "stand-in cohort B")))

    for kind, split in split_defs:
        if min(split.sizes().values()) == 0:
            print(f"skipping {kind} split: one side is empty ({split.sizes()})")
            continue
        imgs = None
        if not real:
            # map frames back to the in-memory arrays by path
            lut_tr = {p: i for i, p in enumerate(train_df.path)}
            lut_te = {p: i for i, p in enumerate(test_df.path)}
            imgs = {"train": np.stack([tr_imgs[lut_tr[p]] for p in split.train.path]),
                    "val": np.stack([tr_imgs[lut_tr[p]] for p in split.val.path])}
            test_images = np.stack([(te_imgs if kind == "cohort" else tr_imgs)[
                (lut_te if kind == "cohort" else lut_tr)[p]] for p in split.test.path])
        else:
            test_images = None
        model = M.build("scratch", n_classes=len(D.CLASSES), width=args.width)
        model, hist, best_val = train(model, split, images=imgs, cfg=cfg,
                                      run_name=f"scratch-{kind}", mlflow_uri=args.mlflow,
                                      tags={"split": kind, "data": "real" if real else "stand-in"})
        y, pred, proba = _eval_frame(model, split.test, test_images, size, bs)
        m = ev.metrics(y, pred, proba)
        lo, hi = ev.bootstrap_ci(y, pred, seed=args.seed)
        warnings_ = split.thin_test()
        splits_out[kind] = {"note": split.note, "metrics": m, "ci": [lo, hi],
                            "provenance": D.provenance(split, real), "history": hist,
                            "best_val_balanced_accuracy": best_val, "warnings": warnings_}
        print(f"[{kind:7}] balanced acc {m['balanced_accuracy']:.4f}  "
              f"(95% CI {lo:.3f}-{hi:.3f})  tumour recall {m['tumour_recall']:.4f}  "
              f"leaked slides {len(split.leaked_slides())}")
        for w in warnings_:
            print(f"          WARNING: {w}")
        if hi - lo < 1e-9 and len(split.test) > 1:
            # Two very different causes, and conflating them is useless to whoever reads the log.
            if m["balanced_accuracy"] > 0.999:
                print("          WARNING: a perfect score with a zero-width interval means the test set is "
                      "too easy or too small to distinguish models, not that the model is finished.")
            else:
                print("          WARNING: zero-width interval with an imperfect score means every class came "
                      "out entirely right or entirely wrong, usually too few test patches per class. "
                      "Treat this number as an artefact, not a result.")

    # ---- 2. models on the honest split ------------------------------------
    honest_kind = "cohort" if "cohort" in splits_out else "slide"
    honest = dict(split_defs)[honest_kind]
    if not real:
        lut_tr = {p: i for i, p in enumerate(train_df.path)}
        lut_te = {p: i for i, p in enumerate(test_df.path)}
        honest_imgs = {"train": np.stack([tr_imgs[lut_tr[p]] for p in honest.train.path]),
                       "val": np.stack([tr_imgs[lut_tr[p]] for p in honest.val.path])}
        honest_test_images = np.stack([(te_imgs if honest_kind == "cohort" else tr_imgs)[
            (lut_te if honest_kind == "cohort" else lut_tr)[p]] for p in honest.test.path])
    else:
        honest_imgs = honest_test_images = None

    trained = {}
    for kind in args.models:
        if kind == "probe":
            continue
        model = (M.build("scratch", n_classes=len(D.CLASSES), width=args.width) if kind == "scratch"
                 else M.build("transfer", n_classes=len(D.CLASSES), pretrained=not args.no_pretrained,
                              backbone=args.backbone))
        label = {"scratch": "SmallCNN (from scratch)",
                 "transfer": f"{args.backbone} (ImageNet transfer)"}[kind]
        if kind == "transfer" and not getattr(model, "weights_are_pretrained", False):
            label += " [RANDOM INIT - weights unavailable]"
        model, hist, best_val = train(model, honest, images=honest_imgs, cfg=cfg,
                                      run_name=f"{kind}-{honest_kind}", mlflow_uri=args.mlflow,
                                      tags={"split": honest_kind, "model": kind})
        y, pred, proba = _eval_frame(model, honest.test, honest_test_images, size, bs)
        m = ev.metrics(y, pred, proba)
        lo, hi = ev.bootstrap_ci(y, pred, seed=args.seed)
        models_out[label] = {"metrics": m, "ci_text": f"{lo:.3f} - {hi:.3f}",
                             "pretrained": bool(getattr(model, "weights_are_pretrained", False)),
                             "trainable_params": M.count_parameters(model), "history": hist}
        trained[label] = model
        R.plot_confusion(ev.confusion(y, pred), RESULTS / f"confusion_{kind}.png",
                         f"{label} - {honest_kind} split" + ("" if real else " [STAND-IN]"))
        print(f"[model  ] {label}: balanced acc {m['balanced_accuracy']:.4f}")

    # ---- 3. frozen encoder + linear probe ---------------------------------
    encoder_name = None
    if "probe" in args.models:
        try:
            enc, dim, encoder_name, enc_size = M.encoder(args.encoder, pretrained=not args.no_pretrained,
                                                         img_size=size)
            pre = bool(getattr(enc, "weights_are_pretrained", False))
            if enc_size != size:
                print(f"          encoder takes {enc_size}x{enc_size}; patches resized from {size}")
            x_tr = P.embed(enc, honest.train, honest_imgs["train"] if honest_imgs else None,
                           size=enc_size, batch_size=bs)
            x_va = P.embed(enc, honest.val, honest_imgs["val"] if honest_imgs else None,
                           size=enc_size, batch_size=bs)
            x_te = P.embed(enc, honest.test, honest_test_images, size=enc_size, batch_size=bs)
            sweep = P.sweep_C(x_tr, honest.train.y.to_numpy(), x_va, honest.val.y.to_numpy(), seed=args.seed)
            best_C = float(sweep.C.iloc[0])
            scaler, clf = P.fit_probe(x_tr, honest.train.y.to_numpy(), C=best_C, seed=args.seed)
            pred, proba = P.probe_predict(scaler, clf, x_te)
            y = honest.test.y.to_numpy()
            m = ev.metrics(y, pred, proba)
            lo, hi = ev.bootstrap_ci(y, pred, seed=args.seed)
            label = f"frozen {encoder_name.split('/')[-1]} + linear probe"
            if not pre:
                label += " [RANDOM INIT - weights unavailable]"
            models_out[label] = {"metrics": m, "ci_text": f"{lo:.3f} - {hi:.3f}", "pretrained": pre,
                                 "trainable_params": int(np.prod(clf.coef_.shape)),
                                 "embedding_dim": int(x_tr.shape[1]), "best_C": best_C,
                                 "C_sweep": sweep.to_dict("records")}
            print(f"[probe  ] {label}: balanced acc {m['balanced_accuracy']:.4f} "
                  f"(dim {x_tr.shape[1]}, C={best_C})")
            if not pre:
                print("          NOTE: encoder weights could not be downloaded, so this row is a code-path "
                      "check and not a comparison.")
        except Exception as e:
            print(f"[probe  ] skipped: {type(e).__name__}: {e}")

    # ---- 4. stress tests ---------------------------------------------------
    if args.stress and trained:
        suite = S.suite(args.seed)
        for label, model in trained.items():
            st = {}
            for name, fn in suite.items():
                y, pred, proba = _eval_frame(model, honest.test, honest_test_images, size, bs, corrupt=fn)
                st[name] = ev.metrics(y, pred, proba)
                st[name]["synthetic_perturbation"] = S.is_synthetic(name)
            stress_out[label] = st
            R.plot_stress(R.stress_table(st), RESULTS / f"stress_{label.split()[0].lower()}.png",
                          f"Robustness - {label}" + ("" if real else " [STAND-IN]"))
            drops = {k: v["balanced_accuracy"] for k, v in st.items() if k != "clean"}
            worst = min(drops, key=drops.get) if drops else None
            if worst:
                print(f"[stress ] {label}: worst is '{worst}' at {drops[worst]:.4f} "
                      f"(clean {st['clean']['balanced_accuracy']:.4f})")

    # ---- 5. real stain test ------------------------------------------------
    stain_rows = None
    if args.stain_root and trained:
        nonorm = _load_tree(args.stain_root, args.per_class_test, args.seed)
        stain_rows = []
        for label, model in trained.items():
            y, pred, proba = _eval_frame(model, nonorm, None, size, bs)
            m = ev.metrics(y, pred, proba)
            base = models_out[label]["metrics"]["balanced_accuracy"]
            stain_rows.append({"model": label, "balanced accuracy (unnormalised)": m["balanced_accuracy"],
                               "balanced accuracy (held-out cohort)": base,
                               "change": m["balanced_accuracy"] - base,
                               "tumour recall (unnormalised)": m["tumour_recall"]})
            print(f"[stain  ] {label}: {m['balanced_accuracy']:.4f} on unnormalised "
                  f"(vs {base:.4f} on the normalised held-out cohort)")

    # ---- write everything --------------------------------------------------
    payload = {"real_data": real, "elapsed_seconds": round(time.time() - t_start, 1),
               "config": {k: v for k, v in vars(args).items() if k != "func"},
               "splits": splits_out, "models": models_out, "stress": stress_out,
               "stain": stain_rows, "encoder": encoder_name}
    R.dump(payload, RESULTS / "results.json")
    if splits_out:
        R.plot_split_comparison(R.leak_table(splits_out), RESULTS / "split_comparison.png",
                                "What the split is worth" + ("" if real else " [STAND-IN]"))
    R.write_report(RESULTS / "report.md", real, splits_out, models_out, stress_out,
                   stain_rows, encoder_name)
    print(f"\nwrote {RESULTS/'results.json'} and {RESULTS/'report.md'} "
          f"({payload['elapsed_seconds']}s)")
    return 0


# ---------------------------------------------------------------------------

def build_parser(quick: bool = False) -> argparse.ArgumentParser:
    """`quick` applies the small-run values as DEFAULTS on the run subparser.

    It has to be the subparser, not the top-level one: a subparser carries its own defaults and they win over
    anything set on the parent, so set_defaults on the parent looks like it works and does nothing.
    """
    p = argparse.ArgumentParser(prog="pathlab", description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("urls", help="print the Zenodo download URLs").set_defaults(func=cmd_urls)

    u = sub.add_parser("unpack", help="unpack a downloaded archive into data/")
    u.add_argument("--archive", required=True); u.add_argument("--dest")
    u.set_defaults(func=cmd_unpack)

    s = sub.add_parser("synth", help="write stand-in patches (NOT histology)")
    s.add_argument("--per-class", type=int, default=24); s.add_argument("--slides", type=int, default=6)
    s.add_argument("--size", type=int, default=64)
    s.set_defaults(func=cmd_synth)

    i = sub.add_parser("index", help="summarise an image folder")
    i.add_argument("--root", required=True); i.set_defaults(func=cmd_index)

    sc = sub.add_parser("splitcheck", help="show slide leakage in a random split")
    sc.add_argument("--root", required=True); sc.add_argument("--seed", type=int, default=0)
    sc.set_defaults(func=cmd_splitcheck)

    r = sub.add_parser("run", help="the whole study")
    r.add_argument("--train-root", help="real training cohort, e.g. data/NCT-CRC-HE-100K")
    r.add_argument("--test-root", help="real held-out cohort, e.g. data/CRC-VAL-HE-7K")
    r.add_argument("--stain-root", help="unnormalised archive, e.g. data/NCT-CRC-HE-100K-NONORM")
    r.add_argument("--per-class", type=int, default=2000, help="cap patches per class in training cohort")
    r.add_argument("--per-class-test", type=int, default=800)
    r.add_argument("--models", nargs="+", default=["scratch", "transfer", "probe"],
                   choices=["scratch", "transfer", "probe"])
    r.add_argument("--backbone", default=M.IMAGENET_BACKBONE)
    r.add_argument("--encoder", default=None, help="timm name of the frozen pathology encoder")
    r.add_argument("--no-pretrained", action="store_true", help="force random init everywhere")
    r.add_argument("--stress", action="store_true", default=True)
    r.add_argument("--no-stress", dest="stress", action="store_false")
    r.add_argument("--epochs", type=int, default=8); r.add_argument("--lr", type=float, default=3e-4)
    r.add_argument("--batch-size", type=int, default=32); r.add_argument("--size", type=int, default=224)
    r.add_argument("--width", type=int, default=32); r.add_argument("--patience", type=int, default=3)
    r.add_argument("--seed", type=int, default=0); r.add_argument("--workers", type=int, default=0)
    r.add_argument("--slides", type=int, default=6, help="stand-in only: number of synthetic slides")
    r.add_argument("--mlflow", default=None, help="MLflow tracking URI, e.g. ./mlruns")
    r.add_argument("--quick", action="store_true",
                   help="small stand-in run, for checking the pipeline; explicit flags still override it")
    r.set_defaults(func=cmd_run)
    if quick:
        r.set_defaults(**QUICK_DEFAULTS)
    return p


# Small, but not so small that nothing learns: a quick run whose models sit at chance proves only that the
# code does not crash, and leaves the stress tests and the split comparison measuring nothing.
# 24 slides and 80 patches per class, not 6 and 40. At 6 slides the grouped split's test set is a single
# slide (int(0.15*6) == 0): every class comes out entirely right or entirely wrong, the bootstrap interval
# collapses to zero width, and a meaningless figure gets reported as confidently as a real one. These values
# are the smallest that clear the project's own thin-test guard, which matters because a check that always
# warns teaches you to ignore the warning.
QUICK_DEFAULTS = {"size": 64, "epochs": 25, "width": 16, "per_class": 80, "per_class_test": 40,
                  "batch_size": 32, "lr": 1e-3, "patience": 8, "slides": 24}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Applied as DEFAULTS rather than after parsing, so a flag the user passed explicitly still wins.
    # Setting them afterwards silently discarded '--quick --epochs 2', which is worse than useless.
    args = build_parser(quick="--quick" in argv).parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
