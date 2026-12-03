# Pathology Validation Lab

Histology patch classification, built around the question that decides whether a model is deployable rather
than the question that wins a benchmark: **how much of the reported accuracy survives contact with a different
patient, a different lab's stain, and a slightly worse scan?**

Three things are measured:

1. **What the split is worth.** The same model and recipe evaluated on a patch-level random split, a
   slide-grouped split, and a genuinely separate cohort of different patients.
2. **Whether a pathology foundation model earns its cost.** A frozen pathology encoder with a linear probe,
   against fine-tuned ImageNet transfer, against a small CNN trained from scratch — all on the held-out cohort.
3. **What breaks it.** Stain shift, hue, brightness, blur, JPEG compression and magnification, each expressed
   as degradation from the clean cohort number. Plus one stain test that is not simulated at all.

---

## ⚠️ Read this before quoting any number in `results/`

This repository currently ships results produced from **procedurally generated stand-in patches, not
histology.** They exist to prove the pipeline runs end to end. They say nothing about tissue classification,
and `results/report.md` says so at the top of the file.

The reason is plain: the machine this was developed on had no network route to Zenodo or Hugging Face, so
neither the real archives nor any pretrained weights could be fetched. Every model in the shipped results is
therefore **randomly initialised**, and the code labels those rows `[RANDOM INIT - weights unavailable]`
rather than quietly reporting them as a comparison.

**To produce real numbers, run it on the real data (below).** The stand-in path and the real path are the same
code, not a toy version and a real version.

---

## The data (you download this)

Kather et al. 2018, [Zenodo record 1214456](https://zenodo.org/records/1214456), CC BY 4.0. Roughly 11 GB.

| Archive | What it is |
|---|---|
| `NCT-CRC-HE-100K.zip` | 100,000 stain-normalised colorectal histology patches, 224×224, 9 tissue classes |
| `NCT-CRC-HE-100K-NONORM.zip` | the same patches **without** stain normalisation |
| `CRC-VAL-HE-7K.zip` | 7,180 patches from **50 different patients** — the only test number worth quoting |

```powershell
python -m pathlab urls          # prints the three URLs
# download them, then:
python -m pathlab unpack --archive .\NCT-CRC-HE-100K.zip
python -m pathlab unpack --archive .\CRC-VAL-HE-7K.zip
python -m pathlab unpack --archive .\NCT-CRC-HE-100K-NONORM.zip
```

The nine classes: adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon mucosa,
cancer-associated stroma, and colorectal adenocarcinoma epithelium (`TUM`). Tumour recall is reported
separately throughout, because a model can look respectable on average while being weak on the one class
anybody cares about.

## Run it

```powershell
# check the pipeline without any real data (stand-in patches; minutes)
python -m pathlab run --quick

# see the leakage argument with no training at all
python -m pathlab splitcheck --root .\data\NCT-CRC-HE-100K

# the real study
python -m pathlab run `
  --train-root .\data\NCT-CRC-HE-100K `
  --test-root  .\data\CRC-VAL-HE-7K `
  --stain-root .\data\NCT-CRC-HE-100K-NONORM `
  --per-class 2000 --epochs 12 --mlflow .\mlruns

python -m pytest -q               # 49 tests
```

`run_all.ps1` does the download, unpack, test and full run in order; `-QuickOnly` stops after the stand-in
check so you can confirm the pipeline works before committing to an 11 GB download.

If Windows blocks the script with a security warning, answer `R` to run it once, or clear it permanently with
`Unblock-File .\run_all.ps1`.

> The script deliberately does **not** use `$ErrorActionPreference = "Stop"`. In Windows PowerShell that turns
> any stderr output from a native command into a terminating error, and Python writes to stderr constantly
> without failing — an ImportError from a probe, a `RuntimeWarning` when model weights cannot be fetched,
> pytest's own summary. Native commands are judged on `$LASTEXITCODE` instead, which is the only thing that
> actually reports whether Python failed. Tested on PowerShell 7.4.6; the compatibility choices
> (`-UseBasicParsing`, the guarded `$PSNativeCommandUseErrorActionPreference`, no 7-only syntax) are there for
> Windows PowerShell 5.1, which has not been tested directly.

**Scale.** `--per-class 2000` caps the training cohort at 18,000 patches, which is a few hours on a CPU and
well under an hour on a consumer GPU. Drop `--per-class` entirely to use all 100,000. The held-out cohort is
capped separately by `--per-class-test`.

**Foundation model weights.** `--encoder` takes any timm name. The defaults try non-gated pathology
self-supervised encoders (Lunit DINO, then Phikon) and fall back to a generic ViT. UNI and Virchow are
stronger and are gated behind licence acceptance on Hugging Face; once you have accepted, pass them with
`--encoder hf_hub:MahmoodLab/UNI`. If weights cannot be fetched the run still completes, flagged, rather than
failing silently or pretending.

---

## What the code does that matters

**The split is the finding.** NCT-CRC-HE-100K's 100,000 patches come from only 86 slides. A patch-level random
split therefore puts patches from the *same slide* in both train and test, and a model can score well by
memorising that slide's stain and scanner rather than learning tissue. `splitcheck` demonstrates this without
training anything, `Split.leaked_slides()` returns the offending slides, and the report states the gap
directly. Slide identity is parsed from Kather's own filenames (`ADI-TCGA-AAICEQFN.tif` → `TCGA-AAICEQFN`); a
filename with no parseable slide gets a stable hash so it lands on exactly one side rather than becoming its
own single-patch "slide".

**The stain test is real, not simulated.** The headline robustness number comes from training on the
normalised archive and testing on Kather's own unnormalised copy of the same patches — a genuine
preprocessing difference, not a colour jitter. The synthetic corruptions are the cheap screen that runs
alongside, and every one of them carries the word `synthetic` in its own name so a results table cannot lose
that fact.

**The probe's scaler is fitted on clean training embeddings and never refitted.** Refitting a scaler on
corrupted data absorbs part of the corruption and understates the damage. There is a test that fails if
somebody changes this.

**Balanced accuracy, not accuracy.** Nine unbalanced classes, one of which (background) is trivial. Per-class
recall, the worst specific confusions, and a bootstrap confidence interval are reported alongside, so a
difference between two models can be read as real or not.

## Bugs the tests caught

- **The grouped split silently emptied the validation set.** With few slides, `int(0.7·n)` and `int(0.85·n)`
  collapse to the same index, so validation got nothing and training ran with no early-stopping signal while
  appearing to work. Each side now gets at least one slide, and fewer than three slides is refused outright.
- **The stand-in generator faked its own leakage.** Both synthetic cohorts used the same slide ids, so the
  cohort split reported slides in common — leakage that came from the generator, not the split. Cohorts now
  take distinct slide prefixes, and a test asserts the clean case *and* the dirty one.
- **`--quick` silently discarded explicitly-passed flags.** It was applied after parsing, so
  `--quick --epochs 2` ran 25 epochs. The values are now defaults on the subparser, where an explicit flag
  beats them — and it had to be the subparser, because a subparser's own defaults win over anything set on the
  parent, so the obvious fix looks like it works and does nothing.
- **The cohort note hardcoded the real dataset names.** A stand-in run produced a note reading "tested on
  CRC-VAL-HE-7K" on patches that never touched it. Names are now passed in.
- **`scikit-learn` 1.7 removed `LogisticRegression(multi_class=...)`**, which silently killed the entire probe
  arm with a `TypeError` caught by a broad `except` and reported as "skipped".
- **The first quick run sat at chance (0.111 = 1/9) and every stress test read identically**, which looked
  like robustness and was actually a model that had learned nothing. A stand-in run whose models sit at chance
  proves only that the code does not crash.
- **A grouped split on few slides reported a meaningless number with perfect confidence.** With 6 slides,
  15% rounds to a one-slide test set; every class then comes out entirely right or entirely wrong and the
  bootstrap interval collapses to zero width. `Split.thin_test()` now refuses to let that pass silently — it
  flags test sets with too few slides, absent classes, or too few patches per class, the run prints the
  warnings, `results.json` records them, and the report heads the affected rows with *"do not quote"*.

  Worth being explicit about the temptation here: the first instinct was to tune the stand-in data until the
  warning stopped firing. That is the same move as tuning a threshold until a model agrees with a reference,
  and it is the thing this project exists to argue against. The warning stays; what changed is that it now
  distinguishes its two causes, because a zero-width interval from a *perfect* score (the test set is too easy)
  is a different problem from one with an imperfect score (too few patches per class). **The stand-in task is
  deliberately easy and will often score 1.0 with that first warning showing. That is expected.**

## Limitations

- **Patch classification, not whole-slide inference.** No tiling of gigapixel slides, no slide-level
  aggregation, no attention-based multiple-instance learning. That is the next layer up and is not here.
- **One tissue type, one scanner, one institution.** Colorectal H&E. Generalisation across organs or scanner
  vendors is not tested, and the "different cohort" is different patients from the same source study.
- **The synthetic corruptions are crude.** Multiplicative colour jitter is not stain deconvolution and
  Gaussian blur is not real defocus. They are a screen, not a substitute for the real stain test.
- **No segmentation, no detection, no spatial or molecular data.** Classification only.
- **No clinical validation of any kind.** Nothing here has been near a pathologist, a diagnostic workflow, or
  a patient.
- **The shipped results are stand-in.** See the warning above.

## Layout

```
pathlab/
  data.py       archives, slide-id parsing, the three splits, stand-in generator, provenance
  datasets.py   PyTorch dataset shared by the real and stand-in paths, label-preserving augmentation
  models.py     SmallCNN, ImageNet transfer, frozen encoder (with input-size negotiation)
  train.py      training loop, early stopping, MLflow
  probe.py      cached embeddings, linear probe, regularisation sweep on validation
  stress.py     the perturbations, each self-labelling as synthetic
  evaluate.py   balanced accuracy, per-class recall, worst confusions, bootstrap CI
  report.py     tables and figures, each carrying its provenance banner
  cli.py        urls / unpack / synth / index / splitcheck / run
tests/          49 tests
results/        report.md, results.json, figures  ← currently STAND-IN
```

## Licence and attribution

Code: MIT. Data: NCT-CRC-HE-100K, NCT-CRC-HE-100K-NONORM and CRC-VAL-HE-7K are
© Kather, Halama & Marx, CC BY 4.0, and are not redistributed here.
