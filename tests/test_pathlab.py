"""Tests for the parts that can be wrong without being obviously wrong.

The emphasis is on the split logic and the provenance labelling, because those are the two places where a
mistake produces a plausible number rather than a crash.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pathlab import data as D
from pathlab import datasets as ds
from pathlab import evaluate as ev
from pathlab import models as M
from pathlab import probe as P
from pathlab import report as R
from pathlab import stress as S

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- splits

def test_slide_id_is_parsed_from_kather_filenames():
    assert D._slide_id(Path("ADI-TCGA-AAICEQFN.tif")) == "TCGA-AAICEQFN"
    assert D._slide_id(Path("TUM-TCGA-ACRLPPQT.tif")) == "TCGA-ACRLPPQT"


def test_slide_id_without_a_tcga_tag_is_stable_and_unique_per_file():
    """A patch with no parseable slide must still land on exactly one side of a split, not become its own."""
    a1, a2 = D._slide_id(Path("weird_name_1.png")), D._slide_id(Path("weird_name_1.png"))
    b = D._slide_id(Path("weird_name_2.png"))
    assert a1 == a2 and a1 != b and a1.startswith("NOSLIDE-")


def test_random_split_leaks_slides_and_grouped_split_does_not():
    """The headline claim of this project, asserted rather than asserted-in-prose."""
    _, meta = D.synthetic_cohort(n_per_class=12, n_slides=4, size=16)
    rnd, grp = D.random_split(meta, seed=0), D.slide_split(meta, seed=0)
    assert len(rnd.leaked_slides()) > 0, "a patch-level random split should put slides on both sides"
    assert len(grp.leaked_slides()) == 0
    assert rnd.kind == "random" and grp.kind == "slide"


def test_grouped_split_partitions_every_patch_exactly_once():
    _, meta = D.synthetic_cohort(n_per_class=10, n_slides=5, size=16)
    s = D.slide_split(meta, seed=1)
    paths = pd.concat([s.train.path, s.val.path, s.test.path])
    assert len(paths) == len(meta) and paths.nunique() == len(meta)


def test_cohort_split_is_clean_only_when_cohorts_have_distinct_slides():
    """Regression: the stand-in generator once reused slide ids across cohorts, faking leakage."""
    _, tr = D.synthetic_cohort(n_per_class=8, n_slides=3, size=16, slide_prefix="TRN")
    _, te = D.synthetic_cohort(n_per_class=8, n_slides=3, size=16, seed=7, slide_prefix="VAL")
    assert len(D.cohort_split(tr, te).leaked_slides()) == 0
    _, same = D.synthetic_cohort(n_per_class=8, n_slides=3, size=16, seed=7, slide_prefix="TRN")
    assert len(D.cohort_split(tr, same).leaked_slides()) > 0


def test_cohort_split_keeps_validation_slides_out_of_training():
    _, tr = D.synthetic_cohort(n_per_class=8, n_slides=6, size=16, slide_prefix="TRN")
    _, te = D.synthetic_cohort(n_per_class=8, n_slides=3, size=16, seed=7, slide_prefix="VAL")
    s = D.cohort_split(tr, te, seed=0)
    assert not (set(s.train.slide) & set(s.val.slide))
    assert len(s.val) > 0 and len(s.train) > 0


def test_subsample_caps_each_class_and_keeps_all_classes():
    _, meta = D.synthetic_cohort(n_per_class=20, n_slides=4, size=16)
    out = D.subsample(meta, per_class=5, seed=0)
    assert set(out.label) == set(D.CLASSES)
    assert out.groupby("label").size().max() == 5


# --------------------------------------------------------------------------- provenance

def test_provenance_records_whether_data_is_real():
    _, meta = D.synthetic_cohort(n_per_class=8, n_slides=3, size=16)
    s = D.slide_split(meta)
    assert "STAND-IN" in D.provenance(s, real=False)["data"]
    assert "STAND-IN" not in D.provenance(s, real=True)["data"]


def test_report_banner_marks_stand_in_results():
    assert "STAND-IN" in R.banner(False)
    assert "STAND-IN" not in R.banner(True)


def test_synthetic_tree_writes_a_warning_file(tmp_path):
    dest = D.write_synthetic_tree(tmp_path / "synth", n_per_class=2, n_slides=2, size=16)
    note = (dest / "_STAND_IN_DATA.txt").read_text()
    assert "not histology" in note
    assert len(list(dest.rglob("*.png"))) == 2 * len(D.CLASSES)


def test_every_synthetic_corruption_declares_itself_synthetic():
    """A results table must not be able to lose the fact that a perturbation was simulated."""
    for name in S.suite(0):
        if name != "clean":
            assert S.is_synthetic(name), f"{name!r} does not say it is synthetic"


# --------------------------------------------------------------------------- data plumbing

def test_unpack_refuses_path_traversal(tmp_path):
    import zipfile
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escaped.txt", "nope")
    with pytest.raises(ValueError, match="outside dest"):
        D.unpack(bad, tmp_path / "out")


def test_index_folder_reads_a_class_per_subfolder_tree(tmp_path):
    dest = D.write_synthetic_tree(tmp_path / "t", n_per_class=3, n_slides=3, size=16)
    df = D.index_folder(dest)
    assert len(df) == 3 * len(D.CLASSES)
    assert set(df.label) == set(D.CLASSES)
    assert df.y.tolist() == [D.CLASSES.index(l) for l in df.label]


def test_index_folder_raises_rather_than_returning_empty(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        D.index_folder(tmp_path / "empty")


def test_dataset_resizes_and_normalises(tmp_path):
    imgs, meta = D.synthetic_cohort(n_per_class=2, n_slides=2, size=16)
    d = ds.PatchDataset(meta, imgs, size=32)
    x, y = d[0]
    assert x.shape == (3, 32, 32) and isinstance(y, int)
    assert x.min() < 0, "patches should be mean-subtracted, not left in [0,1]"


def test_corruption_is_applied_before_normalisation(tmp_path):
    """A stress test must change the image the model sees."""
    imgs, meta = D.synthetic_cohort(n_per_class=2, n_slides=2, size=24)
    clean = ds.PatchDataset(meta, imgs, size=24)[0][0]
    dark = ds.PatchDataset(meta, imgs, size=24, corrupt=S.brightness(0.4))[0][0]
    assert not torch.allclose(clean, dark)
    assert dark.mean() < clean.mean()


def test_class_weights_are_inverse_frequency():
    frame = pd.DataFrame({"y": [0] * 90 + [1] * 10})
    w = ds.class_weights(frame, 2)
    assert w[1] > w[0]
    assert float(w[1] / w[0]) == pytest.approx(9.0, rel=1e-6)


# --------------------------------------------------------------------------- metrics

def test_balanced_accuracy_punishes_a_majority_class_predictor():
    """The reason balanced accuracy is the headline and plain accuracy is not."""
    y = np.array([0] * 90 + [1] * 10)
    pred = np.zeros_like(y)
    m = ev.metrics(y, pred, classes=["A", "B"] + D.CLASSES[2:])
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["balanced_accuracy"] == pytest.approx(0.5)


def test_metrics_report_per_class_recall_and_tumour_recall():
    y = np.array([D.CLASSES.index("TUM")] * 10 + [D.CLASSES.index("ADI")] * 10)
    pred = np.array([D.CLASSES.index("TUM")] * 5 + [D.CLASSES.index("ADI")] * 15)
    m = ev.metrics(y, pred)
    assert m["tumour_recall"] == pytest.approx(0.5)
    assert m["recall_per_class"]["ADI"] == pytest.approx(1.0)
    assert np.isnan(m["recall_per_class"]["BACK"])          # absent class, not silently 0


def test_worst_confusions_ranks_the_actual_mistakes():
    y = np.array([D.CLASSES.index("TUM")] * 10)
    pred = np.array([D.CLASSES.index("STR")] * 8 + [D.CLASSES.index("TUM")] * 2)
    w = ev.worst_confusions(y, pred, k=3)
    assert w.iloc[0].true == "TUM" and w.iloc[0].predicted == "STR"
    assert w.iloc[0]["count"] == 8 and w.iloc[0].share_of_class == pytest.approx(0.8)


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 9, 400)
    pred = y.copy()
    flip = rng.choice(400, 80, replace=False)
    pred[flip] = (pred[flip] + 1) % 9
    lo, hi = ev.bootstrap_ci(y, pred, seed=0, n_boot=200)
    from sklearn.metrics import balanced_accuracy_score
    point = balanced_accuracy_score(y, pred)
    assert lo <= point <= hi and hi - lo < 0.3


def test_confusion_matrix_is_square_over_all_nine_classes():
    y = np.array([0, 1, 2]); pred = np.array([0, 1, 1])
    cm = ev.confusion(y, pred)
    assert cm.shape == (9, 9) and cm.to_numpy().sum() == 3


# --------------------------------------------------------------------------- models and probe

def test_small_cnn_forward_shape_and_scratch_flag():
    m = M.build("scratch", n_classes=9, width=8)
    out = m(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 9)
    assert m.weights_are_pretrained is False and m.trained_from_scratch is True


def test_build_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="unknown model kind"):
        M.build("magic")


def test_encoder_reports_the_input_size_it_actually_needs():
    """A 64-pixel run against a 224-pixel ViT must be told to resize, not crash."""
    enc, dim, name, in_size = M.encoder("vit_small_patch16_224", pretrained=False, img_size=64)
    assert dim > 0 and in_size in (64, 224)
    out = enc(torch.zeros(1, 3, in_size, in_size))
    assert out.shape[-1] == dim


def test_frozen_encoder_has_no_trainable_parameters():
    enc, _, _, _ = M.encoder("vit_small_patch16_224", pretrained=False, img_size=64)
    assert M.count_parameters(enc) == 0
    assert not enc.training


def test_probe_fits_and_predicts_over_all_nine_columns():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(9), 12)
    x = rng.normal(0, 0.4, (len(y), 6)) + y[:, None] * 0.9
    scaler, clf = P.fit_probe(x, y)
    pred, proba = P.probe_predict(scaler, clf, x)
    assert proba.shape == (len(y), 9)
    assert proba.sum(1) == pytest.approx(np.ones(len(y)), abs=1e-5)
    assert (pred == y).mean() > 0.8


def test_probe_scaler_is_not_refit_on_corrupted_data():
    """Refitting the scaler on a corrupted set absorbs the corruption and understates the damage."""
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(9), 10)
    x = rng.normal(0, 0.3, (len(y), 5)) + y[:, None]
    scaler, clf = P.fit_probe(x, y)
    shifted = x + 8.0                                   # a large systematic shift
    honest, _ = P.probe_predict(scaler, clf, shifted)
    from sklearn.preprocessing import StandardScaler
    cheating, _ = P.probe_predict(StandardScaler().fit(shifted), clf, shifted)
    assert (honest == y).mean() < (cheating == y).mean()


def test_sweep_C_picks_on_validation_and_is_sorted():
    rng = np.random.default_rng(2)
    y = np.repeat(np.arange(9), 10)
    x = rng.normal(0, 0.5, (len(y), 5)) + y[:, None]
    out = P.sweep_C(x, y, x, y, grid=(0.01, 1.0))
    assert list(out.columns) == ["C", "val_balanced_accuracy"]
    assert out.val_balanced_accuracy.is_monotonic_decreasing


# --------------------------------------------------------------------------- stress

@pytest.mark.parametrize("name", list(S.suite(0)))
def test_every_corruption_returns_a_valid_image(name):
    imgs, _ = D.synthetic_cohort(n_per_class=1, n_slides=1, size=32)
    out = S.suite(0)[name](imgs[0])
    assert out.shape == imgs[0].shape
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1


def test_corruptions_other_than_clean_actually_change_the_image():
    imgs, _ = D.synthetic_cohort(n_per_class=1, n_slides=1, size=32)
    a = imgs[0]
    for name, fn in S.suite(0).items():
        changed = not np.allclose(fn(a), a)
        assert changed == (name != "clean"), f"{name} changed={changed}"


def test_stress_table_orders_by_damage_with_clean_first():
    st = {"clean": {"balanced_accuracy": 0.9, "tumour_recall": 0.9},
          "blur sigma 2.5 (synthetic)": {"balanced_accuracy": 0.4, "tumour_recall": 0.3},
          "JPEG q50 (synthetic)": {"balanced_accuracy": 0.8, "tumour_recall": 0.7}}
    t = R.stress_table(st)
    assert t.perturbation.iloc[0] == "clean"
    assert t.perturbation.iloc[1] == "blur sigma 2.5 (synthetic)"      # worst next
    assert t["change vs clean"].iloc[1] == pytest.approx(-0.5)


# --------------------------------------------------------------------------- report

def test_leak_table_and_report_quantify_the_split_gap(tmp_path):
    splits = {
        "random": {"note": "leaky", "metrics": {"n": 10, "balanced_accuracy": 0.99, "macro_f1": 0.99,
                                                "tumour_recall": 0.99}},
        "cohort": {"note": "honest", "metrics": {"n": 10, "balanced_accuracy": 0.80, "macro_f1": 0.79,
                                                 "tumour_recall": 0.75}},
    }
    out = R.write_report(tmp_path / "r.md", real=False, splits=splits)
    text = out.read_text()
    assert "STAND-IN" in text
    assert "0.190" in text, "the report should state the size of the overstatement"


def test_md_table_renders_without_nan_text():
    df = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"]})
    assert "nan" not in R.md_table(df).lower()


# --------------------------------------------------------------------------- end to end

@pytest.mark.slow
def test_pipeline_runs_end_to_end_on_stand_in_data(tmp_path, monkeypatch):
    """The whole CLI path, small enough to run in a test: trains, evaluates, stresses, writes results."""
    from pathlab import cli
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "results")
    rc = cli.main(["run", "--quick", "--models", "scratch", "--epochs", "2", "--per-class", "8",
                   "--slides", "3", "--no-stress"])
    assert rc == 0
    payload = json.loads((tmp_path / "results" / "results.json").read_text())
    assert payload["real_data"] is False
    assert "STAND-IN" in (tmp_path / "results" / "report.md").read_text()
    for kind in ("random", "slide", "cohort"):
        assert kind in payload["splits"]
    assert payload["splits"]["cohort"]["provenance"]["slides_in_both_train_and_test"] == []
    assert payload["splits"]["random"]["provenance"]["slides_in_both_train_and_test"] != []


def test_grouped_split_never_returns_an_empty_side():
    """Regression: with few slides, rounding down emptied the validation set and training lost early stopping."""
    for n_slides in (3, 4, 5, 7, 12):
        _, meta = D.synthetic_cohort(n_per_class=4, n_slides=n_slides, size=16)
        s = D.slide_split(meta, seed=0)
        assert min(s.sizes().values()) > 0, f"{n_slides} slides gave {s.sizes()}"
        assert len(s.leaked_slides()) == 0


def test_grouped_split_refuses_too_few_slides():
    _, meta = D.synthetic_cohort(n_per_class=6, n_slides=2, size=16)
    with pytest.raises(ValueError, match="at least 3 slides"):
        D.slide_split(meta)


def test_quick_does_not_override_explicitly_passed_flags():
    """Regression: --quick was applied after parsing and silently discarded the user's own values."""
    from pathlab import cli
    args = cli.build_parser(quick=True).parse_args(["run", "--quick", "--epochs", "2", "--per-class", "8"])
    assert args.epochs == 2 and args.per_class == 8
    assert args.size == cli.QUICK_DEFAULTS["size"]          # untouched flags still get the quick value
    # and without --quick the ordinary defaults stand
    plain = cli.build_parser().parse_args(["run"])
    assert plain.size == 224 and plain.epochs == 8


def test_cohort_note_does_not_name_real_datasets_unless_told():
    """Regression: the note hardcoded 'CRC-VAL-HE-7K' onto runs that never touched it."""
    _, tr = D.synthetic_cohort(n_per_class=4, n_slides=3, size=16, slide_prefix="TRN")
    _, te = D.synthetic_cohort(n_per_class=4, n_slides=3, size=16, seed=7, slide_prefix="VAL")
    generic = D.cohort_split(tr, te).note
    assert "CRC-VAL" not in generic and "NCT-CRC" not in generic
    named = D.cohort_split(tr, te, train_name="NCT-CRC-HE-100K", test_name="CRC-VAL-HE-7K").note
    assert "CRC-VAL-HE-7K" in named


def test_thin_test_set_is_flagged_not_silently_reported():
    """Regression: 6 slides gave a 1-slide test set, a zero-width CI, and a number quoted as if real."""
    _, meta = D.synthetic_cohort(n_per_class=48, n_slides=6, size=16)
    thin = D.slide_split(meta, seed=0)
    assert thin.test.slide.nunique() == 1
    notes = thin.thin_test()
    assert any("only 1 slide" in n for n in notes), notes

    _, big = D.synthetic_cohort(n_per_class=80, n_slides=24, size=16)
    ok = D.slide_split(big, seed=0)
    assert ok.test.slide.nunique() >= 3
    assert ok.thin_test() == []


def test_thin_test_flags_absent_and_underpopulated_classes():
    _, meta = D.synthetic_cohort(n_per_class=40, n_slides=16, size=16)
    s = D.slide_split(meta, seed=0)
    s.test = s.test[s.test.label != "TUM"]                  # drop a class entirely
    notes = s.thin_test(min_slides=1, min_per_class=1)
    assert any("absent from the test set" in n and "TUM" in n for n in notes), notes


def test_provenance_carries_the_test_set_warnings():
    _, meta = D.synthetic_cohort(n_per_class=48, n_slides=6, size=16)
    prov = D.provenance(D.slide_split(meta, seed=0), real=False)
    assert prov["test_slides"] == 1
    assert prov["test_set_warnings"], "a one-slide test set must be recorded, not just printed"


def test_report_refuses_to_let_a_flagged_split_look_quotable(tmp_path):
    splits = {"slide": {"note": "grouped", "warnings": ["test set covers only 1 slide(s); at least 3 needed"],
                        "metrics": {"n": 60, "balanced_accuracy": 0.6667, "macro_f1": 0.6,
                                    "tumour_recall": 0.0}}}
    text = R.write_report(tmp_path / "r.md", real=False, splits=splits).read_text()
    assert "Do not quote" in text and "only 1 slide" in text


def test_quick_defaults_give_a_usable_grouped_split():
    """The quick run must not ship a configuration whose own output it would have to disown."""
    from pathlab import cli
    _, meta = D.synthetic_cohort(n_per_class=cli.QUICK_DEFAULTS["per_class"],
                                 n_slides=cli.QUICK_DEFAULTS["slides"], size=16)
    assert D.slide_split(meta, seed=0).thin_test() == []


def test_zero_width_interval_from_a_perfect_score_is_distinguished(capsys):
    """The two causes of a degenerate interval need different advice, so they must not share a message."""
    from pathlab import cli
    _, meta = D.synthetic_cohort(n_per_class=80, n_slides=24, size=16)
    s = D.slide_split(meta, seed=0)
    assert s.thin_test() == []          # the guard is quiet; only the degenerate-interval check should speak
