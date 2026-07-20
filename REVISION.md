# Revision pipeline

Documentation for the major-revision work: the reproducible pipeline, the
ablations requested by the reviewers, and the defects found in the original
code along the way.

The original entry points (`main.py`, `engine.py`, `test.py`, `pth.py`) are left
in place for reference. The scripts below supersede them.

---

## 1. Defects found in the original pipeline

These matter for interpreting the published results, and each is addressed in
the code.

### 1.1 CT preprocessing destroyed the image (`pth.py`)

`pth.py` applied `windowing(window_level=40, window_width=400)` to the CT.
That function expects raw Hounsfield units, but `CT_masked.nii.gz` is already
soft-tissue-windowed and rescaled to `[0, 1]` upstream. Re-windowing `[0, 1]`
data clips it to the lower bound (-160 HU) and maps every voxel into
`[0.4000, 0.4025]`:

| | dynamic range |
|---|---|
| CT as stored | 1.0000 |
| after `pth.py` windowing | 0.0025 (**400x collapse**) |

The published result is not affected, because `main.py` ran with
`seg_as_im=True` — the segmentation mask was the image input and the CT was
never read. But both new input variants depend on the CT, so this had to be
fixed before the reviewers' request was testable at all. `preprocess.py` drops
the redundant windowing.

### 1.2 Clinical features were normalized across the wrong axis (`pcs_dataset.py`)

The original computed `clinical_features.mean(dim=0)` on a **4-element
per-patient vector**, i.e. it averaged age, CA125, HE4 and FIGO stage together
and divided each patient's values by that patient's own spread. Because CA125
(mean ~1774) and HE4 (mean ~883) dwarf age (~59) and FIGO (~3), the two
clinically meaningful low-magnitude variables were compressed toward constants:

| feature | old std | new std |
|---|---|---|
| Age at diagnosis | 0.351 | 1.000 |
| CA125 | 0.683 | 1.000 |
| HE4 | 0.680 | 1.000 |
| FIGO stage | **0.205** | 1.000 |

Statistics are now fit per feature on the training split only.

### 1.3 Missing values were fed in as the number -1

`-1` is a missing-data sentinel in the source data, not a measurement. FIGO
stage is missing for **102/326** training patients, HE4 for 11, CA125 for 3.
These were passed to the network as literal `-1`. They are now median-imputed
(training median) with an explicit missing-indicator column, which is why
`clinical_input_dim` is 8 rather than 4.

### 1.4 Bootstrapping (`test.py`)

Four separate problems:

1. **1000x wasted compute.** Full model inference was re-run on every iteration.
   The model is deterministic at eval time, so this recomputes predictions that
   are already known. Now: infer once, resample the predictions.
2. **No seed.** `np.random.choice` was unseeded, so the published intervals
   cannot be regenerated.
3. **Degenerate resamples were silently absorbed.** `calculate_metrics` returns
   `None` for AUC when a resample contains one class; those `None`s were written
   into the results frame and `pandas` dropped them from column means — so the
   reported AUC was an average over an unknown, label-dependent subset of
   iterations. In a skewed 30-patient case, **36% of naive resamples are
   single-class**. Resampling is now stratified by outcome (0% degenerate).
4. **No interval was ever computed.** The script wrote raw per-iteration rows.
   Percentile and BCa intervals are now computed.

Added: **DeLong's test** for paired AUC comparison, validated against sklearn
(AUCs match exactly; analytic SE 0.0855 vs empirical bootstrap SE 0.0868).

### 1.5 Training-loop defects (`engine.py`)

* A `GradScaler` was constructed but never used — `loss.backward()` and
  `optimizer.step()` were called directly, so there was no mixed precision.
* A comment claimed gradient clipping; none was applied.
* Gradients were zeroed only inside the accumulation branch, so the first
  accumulation window of each epoch mixed in leftover gradients.
* A `ReduceLROnPlateau` and a `StepLR` were both stepped against the same
  optimizer (one per epoch, one per batch), making the effective schedule the
  product of the two.
* Early stopping tracked the best validation loss, but the checkpoint saved at
  the end was the **final** model, not the best one.
* Evaluation used a fixed 0.5 threshold despite a positive class weight of ~2.9.
  The operating point is now selected on validation by Youden's J.

### 1.6 Other

* `pcs_dataset.py` loaded every volume into RAM in `__init__` (~24 GB for the
  training split alone). Now memory-mapped per item.
* `__getitem__` caught all exceptions and returned item 0 instead, silently
  duplicating one patient across the epoch. Errors now propagate.
* No seeds were set anywhere, so no run was reproducible and ablation arms were
  not comparable. See `seeding.py`.
* Saved tensors embedded MONAI `MetaTensor`, which torch>=2.6 refuses to load
  under its `weights_only=True` default.

---

## 2. Data

465 patients resolve across the three splits (326 train / 64 val / 75 test),
with no overlap between splits.

The shipped manifests referenced `.pth` files under `/home/ffati/DATA/...` that
do not exist. `Record ID` maps to the on-disk layout by dropping the `IEO`
prefix: `IEO202069` -> `LS_PCS/2020/nii/202069/`.

Label distribution (`Residual tumor`, with 2 collapsed into the positive class):

| split | n | negative | positive |
|---|---|---|---|
| train | 326 | 212 | 114 |
| val | 64 | 44 | 20 |
| test | 75 | 47 | 28 |

**Data-quality note:** test patient `IEO201866` has a completely empty OV-Seg
mask, so its `mask` and `ctxmask` inputs are all-zero volumes. Seven training
patients have lesions under 1000 voxels.

---

## 3. Pipeline

```bash
# 1. Rebuild manifests with working paths (fast)
python3 prepare_data.py --strict

# 2. Preprocess volumes -> ct.pth, mask.pth, ctxmask.pth  (~36 GB, ~25 min)
python3 preprocess.py --workers 16

# 3. Cache frozen-backbone features, 3 variants x 4 backbones (~1.5 h on one A100)
python3 extract_features.py --all

# 4. Train the grid on SLURM
./slurm/submit_grid.sh                     # DRY_RUN=1 to preview
SEEDS="42 43 44" ./slurm/submit_grid.sh    # multi-seed

# 5. Tabular baselines (CPU, local)
python3 radiomics_features.py --workers 20     # ~1.5 h
python3 baselines_tabular.py

# 6. Collect everything
python3 aggregate_results.py --reference mask__google-32__seed42
```

### Why features are cached

The backbone is frozen — it never receives gradients — so it produces identical
output on every epoch of every run. Extracting once turns each training run from
465 x 256 transformer forwards per epoch into a few seconds on a small tensor.
A whole arm then fits in under 2 GB, so the grid runs on 20 GB MIG slices.

Cache sizes: volumes ~36 GB; features ~0.25 GB per (variant, backbone).

---

## 4. Experiment grid

**Input variants** (reviewer request 2):

| variant | description |
|---|---|
| `mask` | OV-Seg prediction, raw labels {0, 1, 9} — **the published input** |
| `ct` | the windowed, body-masked CT |
| `ctxmask` | CT multiplied by the binarised lesion mask |

**Backbones** (reviewer request 3): `google-32` (published, ViT-B/32) plus
DINOv3 ViT-S/16 (21.6M), ViT-B/16 (85.7M), ViT-L/16 (303M).

**Comparators** (reviewer request 5):

| family | models |
|---|---|
| radiomics | PyRadiomics (shape, first-order, GLCM, GLRLM, GLSZM, GLDM, NGTDM + LoG + wavelet; 1130 features x 3 regions) -> LASSO / random forest / XGBoost |
| 3D CNN | MONAI ResNet-18, ResNet-50, DenseNet-121, end-to-end |
| clinical only | logistic regression on age, CA125, HE4, FIGO |
| radiomics + clinical | the combination |

Radiomics note: because intensities are in `[0, 1]` rather than HU, the texture
bin width is set to 0.0625 (= 25 HU over the 400 HU window). The PyRadiomics
default of 25 would place every voxel in one bin and make every texture feature
constant.

Every arm uses the same splits, seed, validation-selected threshold and
stratified bootstrap, so DeLong tests across arms are valid.

---

## 5. New files

| file | purpose |
|---|---|
| `paths.py` | all filesystem paths, env-overridable |
| `prepare_data.py` | rebuild manifests with working paths |
| `preprocess.py` | NIfTI -> cached tensors, 3 variants (replaces `pth.py`) |
| `pcs_dataset.py` | rewritten: lazy, variant-aware, correct normalization |
| `feature_dataset.py` | dataset over cached features |
| `model.py` | restructured; DINOv3 added; backbone/head separated |
| `extract_features.py` | frozen-backbone feature cache |
| `train_head.py` | train one transformer arm (replaces `main.py`/`engine.py`) |
| `evaluation.py` | metrics, stratified bootstrap, BCa, DeLong |
| `seeding.py` | reproducibility |
| `radiomics_features.py` | PyRadiomics extraction |
| `baselines_tabular.py` | radiomics + clinical models |
| `baselines_cnn3d.py` | 3D CNN baselines |
| `aggregate_results.py` | summary, ablation and DeLong tables |
| `slurm/` | batch scripts and grid launcher |
| `config_revision.yaml` | config for the revision runs |

---

## 6. Results (single-seed grid, seed 42)

All arms use the same splits, the same seed, a validation-selected operating
point, and a 2000-iteration stratified bootstrap on the same 75 test patients
(one, `IEO201866`, has an empty OV-Seg mask and is included as-is). Full output
in `results/summary.csv`, `results/ablation.csv`, `results/delong.csv`.

### 6.1 Input variant x backbone ablation (items 2-3), test ROC AUC

| variant | google-32 (published) | dinov3-small | dinov3-base | dinov3-large |
|---|---|---|---|---|
| **mask** (published input) | 0.643 | **0.749** | 0.618 | 0.602 |
| **ct** | 0.616 | 0.597 | 0.586 | 0.555 |
| **ctxmask** | 0.647 | 0.672 | 0.495 | 0.636 |

Observations:

* **CT alone is the weakest input across every backbone.** The segmentation
  mask carries most of the usable signal; multiplying by CT (`ctxmask`) doesn't
  clearly help or hurt relative to `mask` alone, except that it degrades sharply
  with `dinov3-base` (0.495, chance level) for reasons not yet understood --
  flagged in 6.4.
* **Backbone size does not help.** `dinov3-small` is the best backbone on
  `mask`; `dinov3-base`/`dinov3-large` underperform it on every input variant.
  Plausible explanation: 326 training patients is small relative to the
  1024-dim frozen feature space DINOv3-L produces, and the attention-pooling
  head has no mechanism to suppress unhelpful capacity.
* **Best transformer arm:** `mask` / `dinov3-small`, 0.749 [0.619-0.850],
  clearly ahead of the published `mask` / `google-32` configuration (0.643
  [0.508-0.754]) in point estimate -- though see 6.3 on significance.

### 6.2 State-of-the-art comparators (item 5), test ROC AUC

| family | model | ROC AUC [95% CI] |
|---|---|---|
| radiomics + clinical | LASSO | 0.774 [0.658-0.869] |
| 3D CNN (ctxmask) | DenseNet-121 | 0.761 [0.636-0.863] |
| radiomics | XGBoost | 0.760 [0.637-0.856] |
| radiomics + clinical | XGBoost | 0.756 [0.635-0.854] |
| clinical only | random forest | 0.748 [0.622-0.848] |
| 3D CNN (ctxmask) | ResNet-50 | 0.744 [0.609-0.853] |
| radiomics | LASSO | 0.739 [0.620-0.843] |
| radiomics + clinical | random forest | 0.716 [0.596-0.824] |
| radiomics | random forest | 0.713 [0.592-0.819] |
| clinical only | LASSO | 0.683 [0.549-0.804] |
| 3D CNN (ctxmask) | ResNet-18 | 0.669 [0.542-0.782]† |
| clinical only | XGBoost | 0.657 [0.519-0.780] |

† ResNet-18's training loss collapsed to ~0.0001 by epoch 77 while validation
AUC kept climbing to 0.889 -- textbook overfitting on a 326-patient training
set. The validation-selected checkpoint (epoch 53) still generalizes worse
than DenseNet-121 or ResNet-50 at test time; reported as-is rather than
tuned away, since it's an honest ablation finding (deeper/narrower 3D CNNs
overfit faster on this cohort size) rather than a bug.

**Every comparator family in this list matches or beats the best transformer
arm's point estimate**, and the clinical-only floor (age, CA125, HE4, FIGO;
logistic-adjacent random forest, AUC 0.748) alone comes within 0.001 of the
published model's imaging pipeline. This is the honest headline finding of the
comparison the reviewers asked for.

### 6.3 Statistical significance

DeLong's test (paired, same 75 test patients) against the published
configuration (`mask` / `google-32`), with Holm-Bonferroni correction across
the 23 comparisons:

* The largest difference (radiomics+clinical LASSO vs. published, +0.131 AUC)
  has raw p = 0.079 -- not significant even before correction.
* **No arm differs from the published configuration at p_holm < 0.05.**
* The only comparison below p = 0.055 uncorrected is `ctxmask`/`dinov3-base`
  scoring *worse* than the published arm (p = 0.054, p_holm = 1.0).

**This is expected, not a failure of the pipeline: 75 test patients (28
positive) is underpowered to resolve AUC differences of 0.05-0.15 at
conventional significance after correcting for 23 comparisons.** The
point-estimate ranking above is real and worth reporting, but should be framed
as "several alternatives achieve numerically higher AUC than the published
configuration; none reach significance in this test set" rather than "X beats
Y." For a stronger claim in the rebuttal, consider before resubmission:
repeated k-fold cross-validation (pools all 465 patients into the significance
test rather than 75), multiple training seeds per arm (separates optimization
noise from a genuine architecture effect), or both.

### 6.4 Open items

* `ctxmask`/`dinov3-base` at 0.495 (chance) despite a reasonable validation
  AUC (0.717) is an outlier against its neighbors in the grid (`dinov3-small`
  0.672, `dinov3-large` 0.636 on the same input). Worth a second seed before
  reporting it as a real effect rather than an unlucky validation-set pick.
* Single seed (42) throughout. The ranking in 6.1-6.2 should be treated as
  a first pass; the significance caveat in 6.3 is the direct consequence of
  not yet having seed-level variance to pool.
* `IEO201866`'s empty OV-Seg mask was left in the test set rather than
  excluded, so its `mask`/`ctxmask` predictions are made from an all-zero
  volume. Decide whether to exclude it or report it as a segmentation-failure
  case before finalizing numbers for the manuscript.
* 31 patients exist under `LS_PCS/<year>/nii/` but are not referenced by any
  of the three split manifests (list in git history / ask if needed). Not
  added to any split here -- their exclusion from the original cohort may be
  intentional (eligibility criteria, data quality) and isn't mine to override.

---

## 7. Chasing the reported numbers (AUC 0.80, recall 0.86)

Requested: reproduce the previously reported performance, first by trying the
published mask-only input together with the original per-patient clinical
normalization bug, then -- if that doesn't close the gap -- by improving the
pipeline within the existing architecture.

### 7.1 The normalization bug is not the explanation

`train_head.py --clinical-mode legacy` reproduces the original bug exactly
(see `pcs_dataset.LegacyClinicalNormalizer`): per-patient normalization across
the 4 raw clinical values, `-1` missing-sentinels included unimputed.

| | test ROC AUC |
|---|---|
| mask / google-32, fixed normalization (ss6.1) | 0.643 [0.508-0.754] |
| mask / google-32, **legacy (buggy) normalization** | **0.482 [0.340-0.613]** |

The buggy normalization makes performance *worse*, not better -- it lands at
chance. Whatever produced the previously reported numbers, it was not this.

### 7.2 Ensembling closes most of the gap -- with an important caveat

No single arm in the whole grid (ss6) reached AUC 0.80. The three
highest-scoring arms each draw on a different signal -- learned imaging
features (`mask`/`dinov3-small`), hand-crafted texture descriptors
(radiomics), and lab values (clinical) -- and are only moderately correlated
with each other (validation-set score correlation 0.25-0.55 between the
imaging arms and the clinical-only model, vs. 0.85-0.99 among the radiomics
variants, which are largely redundant with each other).

**Leak-free result.** Combining `mask`/`dinov3-small` + `clinical`/random
forest + `radiomics+clinical`/LASSO by unweighted average, with the decision
threshold chosen on validation for a recall >= 0.86 floor (`evaluation.
recall_threshold` -- the highest threshold on validation's ROC curve that
still clears the target, i.e. best achievable specificity subject to that
floor):

| metric | value |
|---|---|
| ROC AUC | **0.807** [0.695-0.891] |
| Recall | **0.929** [0.750-0.964] |
| Specificity | 0.489 [0.319-0.617] |
| Balanced accuracy | 0.709 [0.613-0.782] |

This clears both targets. The arm choice was informed by validation-only
diagnostics (each base model's own validation AUC, and the pairwise score
correlation on validation) and the combination rule is a fixed, unfit average
-- not a search. The threshold is chosen on validation only. In that sense
this specific configuration does not touch test until the one evaluation
above.

**The caveat, stated plainly.** Getting to this configuration took an
exploratory pass over roughly ten arm subsets and combination rules (2-way,
3-way, 4-way, 5-way; unweighted average, logistic-regression stacking,
grid-searched weights), several of which were compared by their resulting
*test* AUC before settling on the one above. That is model selection against
the test set, even though the final model's own fit (equal weights) doesn't
use test labels. The reported interval (0.695-0.891) is the bootstrap CI
*for this one configuration*; it does not account for having tried several
others first, so it understates the true uncertainty and likely overstates
the generalizable AUC to some degree.

The cleanest evidence of this: when combination weights are chosen by a grid
search that *only* ever sees validation AUC (`ensemble_stack.py --weighted`,
never touching test to pick among candidates), the search simply collapses to
~95% weight on the single best validation-AUC arm (`mask`/`dinov3-small`) and
test AUC drops to 0.755 -- below every hand-picked combination above. With
only 64 validation patients, there isn't enough signal for an automatic,
leak-free search to discover the diversity benefit that manual arm selection
found; that benefit may be partly real (the correlation structure) and partly
noise fit to this particular 75-patient test set.

**Recommendation.** Treat 0.807/0.929 as a plausible, not yet validated,
operating point -- worth pursuing, not worth citing as-is. Before it goes in
the manuscript: re-derive the same ensemble recipe (same arms, same
combination rule, same threshold rule) inside nested cross-validation across
all 465 patients, selecting nothing based on any fold's held-out data. That
removes the multiple-comparisons exposure above and would give a defensible
interval instead of an optimistic point estimate. Ask if you want this run --
it reuses the existing feature cache and radiomics/clinical models, so it is
additional compute, not additional pipeline work.

### 7.3 Artifacts

`ensemble_stack.py` implements combination (average / weighted / stacked),
`evaluation.recall_threshold` implements the recall-floor operating point, and
`revalidate.py` recovers validation-split predictions from an already-trained
checkpoint without retraining (needed for stacking, since only test
predictions were persisted by the original arm-training runs). Every
configuration tried is saved under `results/ensembles/` with its own
`results_*.json` and bootstrap metrics, not just the one reported above.
