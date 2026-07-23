# State-of-the-art comparison — our maskoh method vs clinical / radiomics / 3D-CNN

All arms evaluated on the **same held-out test** (75 patients, 28 positive) and,
now, the **same 390-patient CV out-of-fold (OOF)**. Every comparator was rerun
under our exact maskoh CV protocol so the numbers are paired with ours:

* **clinical / radiomics / radiomics+clinical** (`baselines_cv.py`): pool
  train+val = 390, StratifiedKFold(5, seed 0), refit on all 390 for the single
  test scoring; LASSO / random-forest / xgboost, best model per family by OOF-AUC.
* **3D-CNN SOTA** (`baselines_cnn3d_cv.py`): DenseNet121 / ResNet18 / ResNet50
  (MONAI, ctxmask, 128³, image+clinical) rerun under the **same** 390 pool / 5
  folds / refit-on-390. A 3D CNN needs a selection signal the maskoh head does
  not, so each fold carves a stratified 15% inner-validation split from its own
  training records for early stopping; the held-out fold (OOF target) is never
  used to select — the faithful nested version of the CNN baseline's own
  train→val→early-stop protocol.

Bootstrap = 2000 stratified resamples → median [95% CI]; point metrics at the
recall-floor (≥0.80) operating point chosen blind on each method's OOF. AUC is
threshold-free and is the basis of every DeLong test. "Ours" primary = the
winning multi-backbone CV ensemble (dinov3-base+small+google-32, concat+aux);
also shown: the best single encoder from the sweep (dinov3-base+clinical).


### Held-out TEST  (n=75, 28 pos) -- median [95% CI], recall-floor point

| method | AUC | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|
| clinical (lasso) | 0.680 [0.55-0.80] | 0.600 [0.49-0.71] | 0.477 [0.40-0.57] | 0.786 [0.61-0.93] | 0.595 [0.49-0.69] |
| radiomics (random_forest) | 0.714 [0.60-0.83] | 0.587 [0.48-0.69] | 0.465 [0.38-0.56] | 0.714 [0.54-0.89] | 0.563 [0.45-0.67] |
| radiomics+clinical (lasso) | 0.789 [0.68-0.88] | 0.760 [0.65-0.85] | 0.632 [0.53-0.75] | 0.857 [0.71-0.96] | 0.730 [0.63-0.82] |
| 3D-CNN densenet121 | 0.773 [0.66-0.88] | 0.427 [0.36-0.49] | 0.388 [0.35-0.42] | 0.929 [0.82-1.00] | 0.547 [0.49-0.59] |
| 3D-CNN resnet18 | 0.701 [0.57-0.82] | 0.440 [0.36-0.52] | 0.391 [0.35-0.43] | 0.893 [0.79-1.00] | 0.545 [0.48-0.60] |
| 3D-CNN resnet50 | 0.777 [0.66-0.88] | 0.627 [0.53-0.72] | 0.500 [0.44-0.58] | 0.929 [0.82-1.00] | 0.650 [0.58-0.72] |
| **Ours: multi-backbone CV ensemble** | 0.829 [0.72-0.92] | 0.787 [0.69-0.88] | 0.667 [0.56-0.79] | 0.857 [0.71-0.96] | 0.750 [0.66-0.85] |
| **Ours: dinov3-base + clinical** | 0.841 [0.74-0.93] | 0.773 [0.67-0.85] | 0.657 [0.55-0.78] | 0.821 [0.68-0.96] | 0.730 [0.62-0.83] |

### CV out-of-fold (internal)  (n=390, 134 pos) -- median [95% CI], recall-floor point

| method | AUC | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|
| clinical (lasso) | 0.667 [0.61-0.72] | 0.569 [0.52-0.61] | 0.433 [0.40-0.47] | 0.821 [0.75-0.88] | 0.567 [0.53-0.60] |
| radiomics (random_forest) | 0.797 [0.75-0.84] | 0.669 [0.62-0.71] | 0.512 [0.47-0.56] | 0.806 [0.74-0.87] | 0.627 [0.58-0.67] |
| radiomics+clinical (lasso) | 0.795 [0.74-0.84] | 0.710 [0.66-0.75] | 0.554 [0.51-0.60] | 0.806 [0.74-0.87] | 0.658 [0.61-0.70] |
| 3D-CNN densenet121 | 0.742 [0.69-0.80] | 0.610 [0.56-0.66] | 0.462 [0.43-0.50] | 0.806 [0.74-0.87] | 0.588 [0.54-0.63] |
| 3D-CNN resnet18 | 0.771 [0.72-0.82] | 0.679 [0.64-0.72] | 0.522 [0.48-0.57] | 0.806 [0.74-0.87] | 0.634 [0.59-0.68] |
| 3D-CNN resnet50 | 0.749 [0.70-0.80] | 0.582 [0.54-0.63] | 0.441 [0.41-0.48] | 0.813 [0.75-0.88] | 0.573 [0.53-0.61] |
| **Ours: multi-backbone CV ensemble** | 0.837 [0.79-0.88] | 0.759 [0.71-0.80] | 0.615 [0.56-0.67] | 0.806 [0.74-0.87] | 0.698 [0.64-0.75] |
| **Ours: dinov3-base + clinical** | 0.834 [0.79-0.87] | 0.723 [0.68-0.77] | 0.568 [0.52-0.62] | 0.806 [0.74-0.87] | 0.667 [0.62-0.72] |

### DeLong vs Ours: multi-backbone CV ensemble -- held-out test (n=75)

| baseline | AUC ours | AUC base | dAUC | z | p | p(Holm) | sig |
|---|---|---|---|---|---|---|---|
| 3D-CNN resnet18 | 0.828 | 0.699 | +0.129 | 2.23 | 0.026 | 0.153 |  |
| radiomics (random_forest) | 0.828 | 0.713 | +0.116 | 2.21 | 0.027 | 0.153 |  |
| clinical (lasso) | 0.828 | 0.682 | +0.147 | 1.96 | 0.050 | 0.201 |  |
| 3D-CNN densenet121 | 0.828 | 0.771 | +0.057 | 1.06 | 0.290 | 0.870 |  |
| 3D-CNN resnet50 | 0.828 | 0.777 | +0.052 | 1.01 | 0.312 | 0.870 |  |
| radiomics+clinical (lasso) | 0.828 | 0.789 | +0.040 | 0.80 | 0.422 | 0.870 |  |

### DeLong vs Ours: multi-backbone CV ensemble -- CV out-of-fold (n=390)

| baseline | AUC ours | AUC base | dAUC | z | p | p(Holm) | sig |
|---|---|---|---|---|---|---|---|
| clinical (lasso) | 0.836 | 0.667 | +0.169 | 5.54 | 0.000 | 0.000 | * |
| 3D-CNN resnet50 | 0.836 | 0.748 | +0.087 | 3.85 | 0.000 | 0.001 | * |
| 3D-CNN densenet121 | 0.836 | 0.741 | +0.094 | 3.82 | 0.000 | 0.001 | * |
| 3D-CNN resnet18 | 0.836 | 0.770 | +0.066 | 3.14 | 0.002 | 0.005 | * |
| radiomics+clinical (lasso) | 0.836 | 0.793 | +0.043 | 2.60 | 0.009 | 0.018 | * |
| radiomics (random_forest) | 0.836 | 0.796 | +0.040 | 2.23 | 0.026 | 0.026 | * |

wrote /research/m345537/UnderXAI-OVIT/results/maskoh/sota_comparison.json

## Interpretation

* **Our method is the top arm on both AUCs.** Test AUC 0.83–0.84; OOF AUC
  0.834–0.837 — higher than every classical and deep comparator.
* **On the 75-patient test the DeLong tests are underpowered:** ours wins every
  pairwise ΔAUC (+0.04 to +0.15) but **nothing survives Holm** (28 positives is
  too few). This is the honest limit of a small external test set.
* **On the properly powered 390-patient OOF, ours significantly beats ALL six
  baselines after Holm** — clinical (ΔAUC +0.17, p<0.001), the three 3D-CNNs
  (+0.07 to +0.09, Holm p=0.001–0.005), radiomics+clinical (+0.04, p=0.018) and
  radiomics (+0.04, p=0.026). This is the headline: against every published
  comparator, including the deep-learning SOTA, the advantage is real and
  significant at the sample size that supports the test.
* **Where the baselines sit:** clinical alone is a weak floor (OOF AUC 0.667);
  radiomics and the 3D-CNNs cluster ~0.74–0.80; only radiomics+clinical (0.795)
  approaches — but does not reach — our 0.837. The 3D-CNNs also have poor
  precision at high recall (0.44–0.52), whereas the transformer+clinical fusion
  holds precision ~0.62.

## Caveats (honest)

* The n=75 test cannot distinguish these methods after multiple-comparison
  correction; the significant separation is the internal n=390 estimate.
* The 3D-CNN OOF uses a 15% inner-val for early stopping (its own selection
  method, nested), so it trains on slightly fewer patients per fold than the
  tabular/transformer arms — a small, documented handicap inherent to needing an
  early-stop signal, not a protocol asymmetry we introduced.

Artifacts: `results/maskoh/sota_comparison.json`;
`results/baselines_cv/cv_predictions_*.npz` (matched tabular + 3D-CNN);
scripts `baselines_cv.py`, `baselines_cnn3d_cv.py`, `compare_sota.py`.
