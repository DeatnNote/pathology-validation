# Results

> Real data: NCT-CRC-HE-100K (train) and CRC-VAL-HE-7K (test, 50 different patients), Kather et al. 2018, CC BY 4.0.

## 1. What the split is worth

The same model and the same training recipe, evaluated three ways.

| split | what it means | n test | balanced accuracy | macro F1 | tumour recall |
|---|---|---|---|---|---|
| random | patch-level random split: patches from one slide land on both sides | 405 | 0.8498 | 0.8450 | 0.8261 |
| slide | grouped by source slide: no slide appears in both train and test | 405 | 0.8397 | 0.8383 | 0.8085 |
| cohort | trained on NCT-CRC-HE-100K, tested on CRC-VAL-HE-7K (separate patients) | 1800 | 0.7700 | 0.7621 | 0.5950 |

**A patch-level random split overstates balanced accuracy by 0.080 against a separate cohort of different patients.**

## 2. Models on the held-out cohort

| model | pretrained weights | trainable params | balanced accuracy | macro F1 | tumour recall | 95% CI (balanced acc) |
|---|---|---|---|---|---|---|
| frozen vit_small_patch16_224.lunit_dino + linear probe | True | 3456 | 0.9289 | 0.9280 | 0.9650 | 0.918 - 0.939 |
| resnet18 (ImageNet transfer) | True | 11181129 | 0.8978 | 0.8939 | 0.9350 | 0.885 - 0.910 |
| SmallCNN (from scratch) | False | 584041 | 0.8044 | 0.7931 | 0.7500 | 0.790 - 0.819 |

Frozen encoder: `hf_hub:1aurent/vit_small_patch16_224.lunit_dino`.

## 3. Stress tests

Each row is the same trained model on the same held-out patches, perturbed before the model sees them. Synthetic corruptions are marked.

### SmallCNN (from scratch)

| perturbation | balanced accuracy | change vs clean | tumour recall |
|---|---|---|---|
| clean | 0.8044 | 0.0000 | 0.7500 |
| stain jitter (strong, synthetic) | 0.1694 | -0.6350 | 0.0000 |
| brightness x1.3 (synthetic) | 0.2333 | -0.5711 | 0.0000 |
| stain jitter (mild, synthetic) | 0.3206 | -0.4839 | 0.0000 |
| blur sigma 2.5 (synthetic) | 0.4367 | -0.3678 | 0.0000 |
| hue rotate 20deg (synthetic) | 0.5217 | -0.2828 | 0.4800 |
| gaussian noise 0.05 (synthetic) | 0.5622 | -0.2422 | 0.9850 |
| half magnification (synthetic) | 0.6261 | -0.1783 | 0.0000 |
| blur sigma 1.0 (synthetic) | 0.6700 | -0.1344 | 0.0600 |
| JPEG q20 (synthetic) | 0.7122 | -0.0922 | 0.8500 |
| JPEG q50 (synthetic) | 0.7561 | -0.0483 | 0.7300 |

### resnet18 (ImageNet transfer)

| perturbation | balanced accuracy | change vs clean | tumour recall |
|---|---|---|---|
| clean | 0.8978 | 0.0000 | 0.9350 |
| JPEG q20 (synthetic) | 0.6028 | -0.2950 | 0.0000 |
| stain jitter (strong, synthetic) | 0.6072 | -0.2906 | 0.2000 |
| brightness x1.3 (synthetic) | 0.6844 | -0.2133 | 0.1750 |
| blur sigma 2.5 (synthetic) | 0.6939 | -0.2039 | 0.6100 |
| JPEG q50 (synthetic) | 0.7333 | -0.1644 | 0.0700 |
| hue rotate 20deg (synthetic) | 0.8028 | -0.0950 | 0.5350 |
| half magnification (synthetic) | 0.8106 | -0.0872 | 0.8000 |
| stain jitter (mild, synthetic) | 0.8333 | -0.0644 | 0.6900 |
| blur sigma 1.0 (synthetic) | 0.8406 | -0.0572 | 0.8550 |
| gaussian noise 0.05 (synthetic) | 0.8533 | -0.0444 | 0.4800 |
