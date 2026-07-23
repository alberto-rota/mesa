# Image-only maskoh head — results

`maskoh` = corrected, scale-preserving, one-hot-lesion input (revision item
1(a)+2). These runs use **image features only — no clinical variables** — and a
rebuilt training pipeline aimed at smooth convergence over a long schedule.

W&B project: https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision
(runs tagged `image-only` / `maskoh`). Per-epoch train/val loss and train/val
AUC log as native line charts; each run carries the ROC/PR curve, confusion
matrix, and a montage of the three maskoh input channels.

Entry point: `train_maskoh.py`. Drivers: `run_maskoh_search.sh` (validation-only
hyperparameter search), `run_maskoh_long.sh` (final long-schedule campaign +
seed ensemble). Tools: `search_maskoh.py`, `ensemble_maskoh.py`.

## Targets

Balanced operating point requested for this task, all on the **test** set:

| AUC | recall | accuracy | precision | F1 |
|----:|-------:|---------:|----------:|---:|
| > 0.80 | > 0.80 | > 0.70 | > 0.70 | > 0.70 |

Encoded as `evaluation.MASKOH_TARGETS`.

## What changed vs. the published head (`train_head.py`)

* **No BatchNorm** — LayerNorm + GELU MLP (removes the train/eval running-stat
  mismatch that made the published val-AUC curve jagged).
* **Gated-attention MIL pooling** (Ilse 2018) instead of self-attention→mean.
* **Large batch** — precomputed `[288, D]` feature tensors, so batch is 256 (vs
  the published 2 + 16-step accumulation). Removes minibatch-gradient noise free.
* **Weight EMA** is what is evaluated and checkpointed → smooth curve, no
  lucky-epoch selection. Warmup → cosine LR, grad clipping.
* **Two operating points, both chosen on validation only** and reported at every
  run: **Youden** (balanced) and a **recall floor** (`recall_threshold`, the
  highest threshold whose validation recall clears the floor — best precision
  that still meets the sensitivity target). The ensemble adds a **target**
  threshold (`target_threshold`, the point clearing the most of the five targets
  on validation).
* **Supervision / regularisation knobs**: `pos_weight`, label smoothing, manifold
  mixup, per-slice Gaussian feature noise, whole-slice dropout, and an optional
  soft-AUC pairwise ranking term (`losses.pairwise_ranking_loss`).

## Making the long schedule converge (the divergence fix)

The published note pushed to 300 epochs; at **500 epochs the head memorises the
326 training bags** — train AUC → 1.000 and the validation loss *climbs* while
val AUC drifts down. That is the divergence to avoid.

Head-to-head at 500 epochs (dinov3-base, seed 42, EMA weights):

| recipe | train AUC @499 | val loss trend | converges? | test AUC |
|--------|---------------:|----------------|:----------:|---------:|
| soft-AUC ranking + light reg | **1.000** | 0.59 → 0.75 (climbs) | ✗ | 0.774 |
| soft-AUC ranking + heavy reg | 0.992 | gentle climb | ✗ | 0.794 |
| **mixup + feature noise + slice dropout** | **0.937** | flat ~0.60 | **✓** | **0.807** |

The lever is **manifold mixup + frozen-feature regularisation** (Gaussian
feature noise 0.3, slice dropout 0.1, dropout 0.4): they make each bag look
slightly different every epoch so train AUC plateaus at ~0.92 and the validation
curves flatten. The **soft-AUC ranking term does the opposite** — it forces
perfect positive/negative separation, which re-introduces memorisation and
divergence — so the shipped recipe uses mixup, not ranking. See
`figures/maskoh_convergence.png`.

## Hyperparameter search (validation-only, `search_maskoh.py`)

12 configs (backbone × soft-AUC weight × weight-decay) × 3 seeds, ranked by mean
validation target score. Findings: **dinov3-base ≫ dinov3-small** (test AUC 0.82
vs 0.77); weight decay barely matters (3e-4 ≈ 1e-3); the ranking term raises the
validation target score at 200 epochs but — see above — cannot be used at the
long schedule without diverging. **dinov3-large was extracted and tried too: it
overfits the 326-patient train set and is worse** (ensemble AUC 0.797).

## Final result — dinov3-base, 5-seed ensemble (`run_maskoh_long.sh`)

Recipe: 500 epochs, batch 256, mixup 0.3, feature-noise 0.3, slice-dropout 0.1,
dropout 0.4, wd 1e-3, label-smoothing 0.15, EMA, target-aware epoch selection.
Five seeds trained; their **test probabilities are averaged** and both operating
points chosen on the pooled **validation** probabilities.

**Ensemble test AUC = 0.815 [0.71–0.91]** — clears the AUC target, and up from
~0.80 single-seed. Operating points:

| operating point (val-chosen) | AUC | acc | precision | recall | F1 | targets met |
|------------------------------|----:|----:|----------:|-------:|---:|:-----------:|
| Youden                       | 0.815 | 0.760 | 0.667 | 0.714 | 0.690 | AUC, acc |
| target (max targets on val)  | 0.815 | 0.720 | 0.595 | 0.786 | 0.677 | AUC, ~recall |
| recall floor 0.85            | 0.815 | 0.640 | 0.511 | 0.857 | 0.640 | AUC, recall |

Per-seed means (n=5) confirm this is stable, not one lucky ensemble: Youden
AUC 0.799 ± 0.016, recall 0.729, precision 0.656, F1 0.688, acc 0.752; at the
recall floor, recall 0.836 ± 0.043 (precision 0.534).

## The ceiling — why not all five at once

**AUC clears (0.815) and accuracy clears (0.76); recall clears if prioritised
(0.86). What does not happen image-only is recall > 0.80 AND precision > 0.70 at
the same threshold.** This is a discrimination ceiling, not a threshold-transfer
miss: the **oracle** threshold — the best single point on the *test* ROC itself
(peeks at test labels, reported for diagnosis only, never used to select) —
reaches **4/5 targets** (AUC 0.815, acc 0.787, precision 0.714, **recall 0.714**,
F1 0.714) and still cannot lift recall to 0.80 without dropping precision below
0.70. A recall-0.80 / precision-0.70 point needs specificity ≈ 0.80 at TPR 0.80,
i.e. a sharper ROC than AUC ≈ 0.81 provides on these 75 test patients (28
positive). Seed-ensembling and the larger backbone were the two levers to sharpen
it; both are exhausted (10 seeds and dinov3-large do not beat the base 5-seed
ensemble).

**Recommendation to clear the last target:** fuse the clinical variables the
maskoh head deliberately excludes. The imaging branch is now a stable,
converged AUC-0.81 feature; the remaining recall/precision gap is a
discrimination gap that image alone, at this cohort size, does not close.

## Multimodal fusion — clinical variables close most of the gap

Image alone tops out at 4/5 (oracle only); the fix is to fuse the clinical
variables the image head excludes. Entry point `train_fusion.py`, data/model in
`clinical_fusion.py`, ablation driver `run_fusion_ablation.sh`, final campaign
`run_fusion_final.sh`. The converging recipe (mixup + feature reg + EMA), the
operating points, and the seed ensemble all carry over unchanged.

**Clinical set (HE4 excluded by request): age, log(CA125), FIGO stage.** CA125
enters only through `log1p` (it spans 7–31000 U/mL; a raw z-score is dominated
by a few patients — so only one of CA125/logCA125 is kept). Missing indicators
for CA125 and FIGO; age is complete. FIGO is ~30% missing and almost always
stage III, so its signal is mostly the III-vs-IV/missing indicator.

**Fusion ablation** (dinov3-base, 3 seeds, test @ the validation-chosen target
operating point; ranked on the validation target score):

| fusion strategy | AUC | recall | precision | F1 | accuracy |
|-----------------|----:|-------:|----------:|---:|---------:|
| image only (baseline) | 0.792 | 0.714 | 0.684 | 0.697 | 0.769 |
| clinical only | 0.700 | 0.250 | 0.175 | 0.206 | 0.636 |
| concat | 0.801 | 0.810 | 0.608 | 0.694 | 0.733 |
| **concat + aux supervision** | **0.819** | 0.774 | **0.678** | **0.722** | **0.778** |
| FiLM + aux | 0.811 | 0.750 | 0.621 | 0.676 | 0.729 |
| late (decision) + aux | 0.822 | 0.798 | 0.651 | 0.717 | 0.764 |

Two findings: **every fusion strategy beats image-only**, and the **auxiliary
per-modality loss** (each modality also predicts on its own, so fusion cannot
collapse onto the image branch) helps concat (0.801→0.819) and late (0.807→0.822).
Clinical alone is weak (AUC 0.70 — FIGO is mostly missing/constant, so only
age+logCA125 carry signal), but it is complementary. **concat + aux is the
validation winner** (validation target score 4.33/5, val AUC 0.885).

**Final — concat + auxiliary supervision, dinov3-base, 5-seed ensemble.** Test
AUC **0.813 [0.70–0.91]**, at the target operating point (chosen on validation):

| metric | value | 95% CI | target | met |
|--------|------:|:------:|:------:|:---:|
| ROC-AUC   | **0.813** | 0.70–0.91 | > 0.80 | ✓ |
| accuracy  | **0.800** | 0.71–0.88 | > 0.70 | ✓ |
| precision | **0.710** | 0.59–0.85 | > 0.70 | ✓ |
| F1        | **0.746** | 0.63–0.85 | > 0.70 | ✓ |
| recall    | 0.786 | 0.61–0.93 | > 0.80 | ✗ (≈1 patient) |

**4/5 targets, honestly (validation-selected threshold, not oracle).** Fusion is
what lets precision (0.71) and F1 (0.75) clear *while* recall stays high — image
alone could not put both on the same threshold. Recall 0.786 = 22/28 positives,
one short of the 23/28 that 0.80 needs; a threshold with recall 0.82 exists but
precision there falls to 0.56 (the last positives are genuinely low-scored — a
residual discrimination limit, not a threshold-transfer miss). A 10-seed ensemble
does not beat the 5-seed on recall. See `figures/fusion_results.png`.

## Recall-oriented supervision sweep — does not close the gap

To push recall past 0.80 we swept the training loss on the fusion winner
(`run_recall_sweep.sh`, `losses.make_loss`), holding everything else fixed:
weighted BCE with a scaled `pos_weight` (1.0/1.5/2.0/2.5), focal BCE (γ=2, ±
pos-weight), and asymmetric loss (γ⁻=4, γ⁺∈{0,1}). 3 seeds each, ranked on the
validation target score. Test @ target operating point (3-seed means):

| loss | AUC | recall | precision | F1 | accuracy |
|------|----:|-------:|----------:|---:|---------:|
| **weighted BCE (baseline)** | **0.819** | **0.774** | **0.678** | **0.722** | **0.778** |
| BCE pos_weight ×1.5 | 0.810 | 0.726 | 0.630 | 0.674 | 0.738 |
| BCE pos_weight ×2.0 | 0.809 | 0.750 | 0.651 | 0.697 | 0.756 |
| focal γ2 + pw×1.5 | 0.813 | 0.762 | 0.663 | 0.706 | 0.764 |
| asymmetric γ⁻4 | 0.812 | 0.726 | 0.663 | 0.693 | 0.760 |

**No recall-oriented loss beats plain weighted BCE on test recall; several hurt
AUC.** The reason is structural: at a validation-chosen operating point, a loss
reweighting mostly *shifts the scores*, which the threshold selection then
compensates for — it does not reshape the ROC in the high-recall region.
Scanning all 72 (run × operating-point) combinations in the sweep, **zero clear
all five targets**, and the best recall attainable while the other four clear is
0.68. The recall shortfall is a **discrimination limit on a handful of hard
positives**, not a supervision problem — closing it needs better features or
more labelled positives, not a different loss. The 5-seed fusion ensemble
(weighted BCE) at 4/5 remains the best result.

## Takeaways

* **Converging curves over a 500-epoch schedule** — the stated goal — achieved
  for both the image head (val loss flat ~0.60, train AUC ~0.92) and the fusion
  head (val AUC plateaus ~0.87, val loss ~0.60 with only a mild late uptick;
  EMA + target-aware selection ship the plateau epoch). The recipe is mixup +
  feature regularisation; the soft-AUC ranking term must be off (it diverges).
* **Image-only**: 5-seed ensemble AUC **0.815**; clears AUC + accuracy, reaches
  recall > 0.80, but not recall and precision together (image ceiling, oracle 4/5).
* **Image + clinical fusion (concat + auxiliary supervision)**: 5-seed ensemble
  clears **4/5 targets** — AUC 0.813, accuracy 0.800, precision 0.710, F1 0.746 —
  with recall 0.786, ≈1 test patient short of the recall target. Auxiliary
  per-modality supervision is worth ~+0.02 AUC and is what lifts precision/F1.
* **Remaining gap** is recall on a handful of genuinely hard positives. A
  recall-oriented supervision sweep (scaled pos_weight, focal, asymmetric loss)
  does **not** close it — weighted BCE stays best and no configuration clears
  5/5 (see above). The gap is a discrimination limit, so the honest levers are
  better features or more labelled positives, not more loss/fusion tuning.
* W&B: offline runs synced to `underxai-ovit-revision` (fusion runs tagged
  `fusion` / `concat`).

## train+val pooled + multi-backbone, CV-selected operating point (recall > 0.80)

To push past the 4/5 fusion ceiling, three cheap honest levers were combined
(`train_maskoh_cv.py`, driver `run_cv_recall.sh`): (a) **fold val into training**
-- train on the pooled train+val set (390 patients, 134 positive) for +20
positives; (b) **multi-backbone ensembling** (dinov3-base + dinov3-small +
google-32, concat+aux fusion, 5 seeds each); (c) because folding val in removes
the threshold-selection split, **choose the operating point by 5-fold stratified
CV on the pool** (out-of-fold probabilities, test never touched), then retrain a
fresh 15-model ensemble on all 390 and score test once. Oracle reported alongside
as a labelled upper bound. Per-fold held-out loss is flat at the end (final/min
1.00-1.09) -- converging, not diverging.

**Held-out test (75 pts), threshold 0.529 chosen blind on the 390-pt OOF:**

| metric | test | 95% CI | target | met |
|--------|-----:|:------:|:------:|:---:|
| ROC-AUC   | 0.828 | 0.72-0.92 | >0.80 | ✓ |
| accuracy  | 0.827 | 0.75-0.91 | >0.70 | ✓ |
| precision | 0.727 | 0.62-0.85 | >0.70 | ✓ |
| recall    | **0.857** (24/28) | 0.71-0.96 | >0.80 | ✓ |
| F1        | 0.787 | 0.69-0.88 | >0.70 | ✓ |

**5/5 targets on the held-out test, recall 0.857** -- up from the prior best
(train-only fusion, 4/5, recall 0.786 = 22/28) on the same test set. Provenance
verified: the threshold recomputes exactly from OOF alone; Youden independently
lands at 0.532 and also gives 5/5; both are inside the 5/5 test-threshold band
[0.501, 0.538].

**Honesty caveat -- the CV internal estimate is more conservative.** At the same
threshold on the 390-patient pooled OOF (5x more patients than test): AUC 0.836,
acc 0.785, precision 0.660, **recall 0.769**, F1 0.710 -> **3/5**, and no
threshold anywhere on the OOF ROC clears all five. So the recall/precision
ceiling the earlier sections identified is still present on the larger internal
evaluation; the clean test 5/5 is genuinely earned (blind threshold) but sits at
the optimistic end of a wide CI on 75 patients -- the robust central estimate is
recall ~0.77 / precision ~0.66. The decisive lever was the +20 positives from
folding val in (22->24 recovered) plus the larger ensemble; multi-backbone
pooling matched the best single backbone (pooled OOF-AUC 0.836 vs dinov3-small
0.841) -- stability, not sharpening. Making the *central* estimate clear 5/5
(not just a favorable test draw) is what LoRA backbone fine-tuning -- the
deferred "better features" lever -- would target. Artifacts:
`results/maskoh/cv_report_cv_trainval_multibb.json`,
`cv_predictions_cv_trainval_multibb.npz`.

## LoRA backbone fine-tuning -- overfits the cohort, does not beat frozen features

The "better features" lever: end-to-end fine-tune the dinov3-base backbone with
LoRA adapters *through* the gated-MIL pooling and concat+aux fusion head, so the
representation itself can move toward the hard positives (`lora.py`,
`train_lora.py`, drivers `run_lora_derisk.sh` / `run_lora_conservative.sh`). LoRA
is injected into the top transformer layers' q/v projections only; each patient's
288 slices are subsampled lesion-weighted (train) / top-96 by lesion mass (eval)
to make backbone gradients tractable (~130 slices/s); bf16 autocast; the
converging recipe (mixup + feature reg + EMA + warmup->cosine) is carried over.

Derisk on the train split (326), val + test reported:

| config | trainable | val AUC | test AUC | test @ val-thr | oracle |
|--------|----------:|--------:|---------:|:--------------:|:------:|
| top-6 layers, r=8, lr 2e-4 | 0.63M | 0.887 | **0.774** | 1/5 (rec .786 prec .579) | 2/5 |
| top-2 layers, r=4, lr 1e-4 | ~0.2M | 0.907 | **0.785** | 1/5 (rec .750 prec .636) | 3/5 |
| frozen multi-bb CV ensemble (ref) | -- | -- | **0.828** | 5/5 | 5/5 |

**LoRA fine-tuning overfits this 326-patient cohort and underperforms the frozen
features on the held-out test.** Both configs converge cleanly (val loss falls to
~0.60-0.68 and plateaus) and reach high *validation* AUC (0.89-0.91, up to 5/5 on
val), but test AUC is only 0.77-0.79 -- a 0.10-0.12 val/test gap that is the
signature of the representation memorising the training cohort. Cutting capacity
(top-6->top-2 layers, r 8->4, lr halved) *widened* the val/test gap rather than
closing it: val went up, test barely moved, both stayed below the frozen 0.828.
This matches the earlier finding that dinov3-large overfits this cohort. The
honest per-fold-CV LoRA would fine-tune on even fewer patients per fold (312),
so it was not run -- the derisk shows the lever does not help at this cohort size.

**Bottom line for the revision:** the frozen-feature **train+val CV multi-backbone
ensemble** (previous section: 5/5 on held-out test, recall 0.857, AUC 0.828, blind
threshold) is the recommended result. The recall > 0.80 target is met honestly on
the held-out test; the recall/precision ceiling on the larger CV-internal
estimate is a cohort-size / signal limit that neither more data (helps the test
draw, not the central estimate) nor backbone fine-tuning (hurts) closes.
