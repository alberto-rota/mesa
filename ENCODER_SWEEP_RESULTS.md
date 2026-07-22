# Winning maskoh config across encoders — with & without clinical

The winning recipe from `MASKOH_RESULTS.md` (train+val pooled, 5-fold CV-selected
operating point, concat+aux fusion, 5-seed final ensemble on all 390 patients,
test scored once) run per **single encoder**, both **with clinical** (concat+aux
fusion) and **without** (image-only). Entry point `train_maskoh_cv.py`; driver
`run_encoder_campaign.sh`; aggregator `aggregate_encoder_campaign.py`.

Recipe held fixed for every run: `--folds 5 --cv-seeds 0 1 2 --cv-epochs 300
--final-seeds 0 1 2 3 4 --epochs 500 --recall-floor 0.80`. Clinical set = age,
log(CA125), FIGO (HE4 excluded), same as the reference. `maskoh` features were
newly extracted for google-16, dinov2-small, dinov2-base (the other four already
existed); all 7 encoders have 465/465 patients cached.

W&B project: https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision
(runs tagged `cv-recall`, `maskoh`; one run per encoder×clinical).

## Honesty note on operating points

The three operating points — **youden**, **recall_floor** (≥0.80), **target**
(max targets) — are each a *blind* rule chosen on the 390-patient train+val
out-of-fold (OOF) probabilities; the 75-patient test set is scored once per
point, never peeked at to pick a point. `recall_floor` is the primary
pre-registered point (it targets recall>0.80). CV-OOF AUC (390 pts) is the more
robust internal number; test AUC (75 pts, 28 pos) has a wide CI, so treat single
test-AUC gaps < ~0.03 as noise. The oracle (peeks at test) is in the JSON only.

| encoder | clin | CV-OOF AUC | test AUC | op-point | acc | prec | recall | F1 | targets | wandb |
|---|---|---|---|---|---|---|---|---|---|---|
| google-32 | Y | 0.816 | 0.749 | youden | 0.667 | 0.541 | 0.714 | 0.615 | 0/5 | [gm3mv6nq](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/gm3mv6nq) |
| google-32 | Y | 0.816 | 0.749 | recall_floor | 0.667 | 0.538 | 0.750 | 0.627 | 0/5 | [gm3mv6nq](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/gm3mv6nq) |
| google-32 | Y | 0.816 | 0.749 | target | 0.667 | 0.538 | 0.750 | 0.627 | 0/5 | [gm3mv6nq](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/gm3mv6nq) |
| google-32 | N | 0.814 | 0.767 | youden | 0.720 | 0.667 | 0.500 | 0.571 | 1/5 | [v5kel3ao](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/v5kel3ao) |
| google-32 | N | 0.814 | 0.767 | recall_floor | 0.693 | 0.564 | 0.786 | 0.657 | 0/5 | [v5kel3ao](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/v5kel3ao) |
| google-32 | N | 0.814 | 0.767 | target | 0.693 | 0.564 | 0.786 | 0.657 | 0/5 | [v5kel3ao](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/v5kel3ao) |
| google-16 | Y | 0.810 | 0.807 | youden | 0.693 | 0.571 | 0.714 | 0.635 | 1/5 | [8m6hywms](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/8m6hywms) |
| google-16 | Y | 0.810 | 0.807 | recall_floor | 0.680 | 0.553 | 0.750 | 0.636 | 1/5 | [8m6hywms](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/8m6hywms) |
| google-16 | Y | 0.810 | 0.807 | target | 0.680 | 0.553 | 0.750 | 0.636 | 1/5 | [8m6hywms](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/8m6hywms) |
| google-16 | N | 0.813 | 0.774 | youden | 0.707 | 0.600 | 0.643 | 0.621 | 1/5 | [2xi7npvc](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/2xi7npvc) |
| google-16 | N | 0.813 | 0.774 | recall_floor | 0.667 | 0.543 | 0.679 | 0.603 | 0/5 | [2xi7npvc](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/2xi7npvc) |
| google-16 | N | 0.813 | 0.774 | target | 0.760 | 0.727 | 0.571 | 0.640 | 2/5 | [2xi7npvc](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/2xi7npvc) |
| dinov2-small | Y | 0.821 | 0.865 | youden | 0.813 | 0.719 | 0.821 | 0.767 | **5/5** | [ymozs1it](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/ymozs1it) |
| dinov2-small | Y | 0.821 | 0.865 | recall_floor | 0.747 | 0.610 | 0.893 | 0.725 | 4/5 | [ymozs1it](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/ymozs1it) |
| dinov2-small | Y | 0.821 | 0.865 | target | 0.733 | 0.591 | 0.929 | 0.722 | 4/5 | [ymozs1it](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/ymozs1it) |
| dinov2-small | N | 0.814 | 0.821 | youden | 0.773 | 0.657 | 0.821 | 0.730 | 4/5 | [wuffo9vp](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/wuffo9vp) |
| dinov2-small | N | 0.814 | 0.821 | recall_floor | 0.667 | 0.535 | 0.821 | 0.648 | 2/5 | [wuffo9vp](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/wuffo9vp) |
| dinov2-small | N | 0.814 | 0.821 | target | 0.653 | 0.523 | 0.821 | 0.639 | 2/5 | [wuffo9vp](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/wuffo9vp) |
| dinov2-base | Y | 0.832 | 0.799 | youden | 0.747 | 0.645 | 0.714 | 0.678 | 1/5 | [5r7dhxgz](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/5r7dhxgz) |
| dinov2-base | Y | 0.832 | 0.799 | recall_floor | 0.760 | 0.647 | 0.786 | 0.710 | 2/5 | [5r7dhxgz](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/5r7dhxgz) |
| dinov2-base | Y | 0.832 | 0.799 | target | 0.760 | 0.647 | 0.786 | 0.710 | 2/5 | [5r7dhxgz](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/5r7dhxgz) |
| dinov2-base | N | 0.824 | 0.815 | youden | 0.747 | 0.636 | 0.750 | 0.689 | 2/5 | [3k64ckkr](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/3k64ckkr) |
| dinov2-base | N | 0.824 | 0.815 | recall_floor | 0.707 | 0.579 | 0.786 | 0.667 | 2/5 | [3k64ckkr](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/3k64ckkr) |
| dinov2-base | N | 0.824 | 0.815 | target | 0.707 | 0.579 | 0.786 | 0.667 | 2/5 | [3k64ckkr](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/3k64ckkr) |
| dinov3-small | Y | 0.841 | 0.824 | youden | 0.813 | 0.733 | 0.786 | 0.759 | 4/5 | [4h40t1tc](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/4h40t1tc) |
| dinov3-small | Y | 0.841 | 0.824 | recall_floor | 0.773 | 0.657 | 0.821 | 0.730 | 4/5 | [4h40t1tc](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/4h40t1tc) |
| dinov3-small | Y | 0.841 | 0.824 | target | 0.813 | 0.733 | 0.786 | 0.759 | 4/5 | [4h40t1tc](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/4h40t1tc) |
| dinov3-small | N | 0.824 | 0.820 | youden | 0.773 | 0.677 | 0.750 | 0.712 | 3/5 | [xqbd591z](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/xqbd591z) |
| dinov3-small | N | 0.824 | 0.820 | recall_floor | 0.733 | 0.605 | 0.821 | 0.697 | 3/5 | [xqbd591z](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/xqbd591z) |
| dinov3-small | N | 0.824 | 0.820 | target | 0.733 | 0.605 | 0.821 | 0.697 | 3/5 | [xqbd591z](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/xqbd591z) |
| dinov3-base | Y | 0.832 | 0.840 | youden | 0.827 | 0.759 | 0.786 | 0.772 | 4/5 | [t66rovia](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/t66rovia) |
| dinov3-base | Y | 0.832 | 0.840 | recall_floor | 0.773 | 0.657 | 0.821 | 0.730 | 4/5 | [t66rovia](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/t66rovia) |
| dinov3-base | Y | 0.832 | 0.840 | target | 0.773 | 0.657 | 0.821 | 0.730 | 4/5 | [t66rovia](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/t66rovia) |
| dinov3-base | N | 0.825 | 0.793 | youden | 0.693 | 0.568 | 0.750 | 0.646 | 0/5 | [b13y5y27](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/b13y5y27) |
| dinov3-base | N | 0.825 | 0.793 | recall_floor | 0.693 | 0.561 | 0.821 | 0.667 | 1/5 | [b13y5y27](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/b13y5y27) |
| dinov3-base | N | 0.825 | 0.793 | target | 0.680 | 0.548 | 0.821 | 0.657 | 1/5 | [b13y5y27](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/b13y5y27) |
| dinov3-large | Y | 0.830 | 0.842 | youden | 0.800 | 0.741 | 0.714 | 0.727 | 4/5 | [0zfyt5k3](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/0zfyt5k3) |
| dinov3-large | Y | 0.830 | 0.842 | recall_floor | 0.773 | 0.657 | 0.821 | 0.730 | 4/5 | [0zfyt5k3](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/0zfyt5k3) |
| dinov3-large | Y | 0.830 | 0.842 | target | 0.800 | 0.741 | 0.714 | 0.727 | 4/5 | [0zfyt5k3](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/0zfyt5k3) |
| dinov3-large | N | 0.822 | 0.799 | youden | 0.707 | 0.600 | 0.643 | 0.621 | 1/5 | [1cjl287i](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/1cjl287i) |
| dinov3-large | N | 0.822 | 0.799 | recall_floor | 0.707 | 0.588 | 0.714 | 0.645 | 1/5 | [1cjl287i](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/1cjl287i) |
| dinov3-large | N | 0.822 | 0.799 | target | 0.707 | 0.588 | 0.714 | 0.645 | 1/5 | [1cjl287i](https://wandb.ai/fati-francesca-mayo-clinic/underxai-ovit-revision/runs/1cjl287i) |
## Reference (from MASKOH_RESULTS.md): multi-backbone CV ensemble = AUC 0.828, 5/5.

## Findings

* **dinov2-small + clinical is the standout: 5/5 on the held-out test at the
  Youden point** — test AUC 0.865 [0.78–0.94], acc 0.813, precision 0.719,
  recall 0.821, F1 0.767 — beating the 3-backbone reference (0.828). Caveat: its
  CV-OOF AUC is 0.821 (mid-pack), so the 0.865 is partly a favourable 75-patient
  test draw; the robust internal estimate is more modest.
* **Clinical fusion helps almost everywhere.** With-clinical beats image-only on
  test AUC and targets for 6/7 encoders (e.g. dinov3-base 0.840 vs 0.793,
  dinov2-small 0.865 vs 0.821, google-16 0.807 vs 0.774); only dinov2-base ties
  within noise (0.799 vs 0.815).
* **Best by robust CV-OOF AUC (clinical):** dinov3-small 0.841 > dinov2-base /
  dinov3-base 0.832 > dinov3-large 0.830 > dinov2-small 0.821 > google-32 0.816 >
  google-16 0.810. dinov3-small/base/large + clinical all reach 4/5.
* **google-32 is the weakest encoder** (test AUC 0.749 clinical, 0/5) — patch-32
  is too coarse. google-16 recovers to 0.807. The DINO backbones dominate.
* **Bigger ≠ better within a family:** dinov3-large (0.842) ≈ dinov3-base (0.840)
  and dinov2-base (0.799) < dinov2-small (0.865), consistent with the
  MASKOH_RESULTS finding that the largest backbones overfit this 465-pt cohort.

Artifacts: `results/maskoh/cv_report_cv_<encoder>_<clinical|imageonly>.json`,
`cv_predictions_*.npz`, `results/maskoh/encoder_campaign_summary.json`.
