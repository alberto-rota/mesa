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
