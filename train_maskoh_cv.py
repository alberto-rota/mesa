"""
Combine train+val, select the operating point by internal cross-validation, and
score the test set once -- the "cheap levers" pass toward recall > 0.80.

Rationale
---------
The image-only / fusion maskoh head tops out at 4/5 study targets; the one miss
is recall (0.786 = 22/28 test positives, one short of the 23/28 that 0.80 needs).
``MASKOH_RESULTS.md`` argues this is a discrimination limit on a handful of hard
positives, and that the two honest levers left are *more labelled positives* and
*better features*. This script pulls the first, plus a feature-diversity lever
that the seed-only ensembling never used:

* **Fold val into training.** Train on the pooled train+val set (390 patients,
  134 positive) instead of train alone (326 / 114). That is +20 positives for
  the model to learn the hard cases from -- the "more labelled positives" lever.

* **Multi-backbone ensembling.** Average probabilities across dinov3-base,
  dinov3-small and google-32, not just seeds of one backbone. Different backbones
  miss *different* hard positives, so their average sharpens the pooled ROC more
  than seeds of a single backbone -- a decorrelation the prior seed ensemble
  could not get. This is the cheap stand-in for "better features" before LoRA.

Honesty
-------
Folding val into training removes the held-out split that used to choose the
threshold, so the operating point is chosen by **internal stratified K-fold
cross-validation on the train+val pool**: every patient gets an out-of-fold
(OOF) probability from models that never saw it, the thresholds are picked on
those pooled OOF probabilities, and the **test set is touched exactly once** at
those thresholds. The final shipped model is a fresh seed x backbone ensemble
retrained on all 390 patients. The per-fold held-out loss curve is recorded so
convergence can be verified (the "validation loss should be converging" ask).

For diagnosis the script also reports the **oracle** threshold -- the best point
on the *test* ROC itself. It peeks at test labels and is NEVER used to select
anything; it is the upper bound that separates "the CV threshold did not
transfer" from "no threshold on this ROC clears the target" (per the user's
"report the oracle too" request).

Usage:
    python train_maskoh_cv.py --fusion concat --aux-weight 0.3 \
        --backbones dinov3-base dinov3-small google-32 \
        --cv-seeds 0 1 2 --final-seeds 0 1 2 3 4 --folds 5
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

import evaluation
import paths
import wandb_logging
from clinical_fusion import FusionClinicalNormalizer, FusionDataset, FusionHead
from losses import make_loss
from seeding import seed_worker, seeded_generator, set_seed
from train_fusion import default_cfg

VARIANT = "maskoh"


# --------------------------------------------------------------------------
# Data pooling.
# --------------------------------------------------------------------------
def load_records(split: str, excluded_years=(2015,)) -> list[dict]:
    with open(paths.MANIFEST_DIR / f"{split}.json") as h:
        return [p for p in json.load(h)["patients"] if p["year"] not in excluded_years]


def pool_labels(records: list[dict]) -> np.ndarray:
    return np.asarray([min(int(r["label"]), 1) for r in records], dtype=int)


# --------------------------------------------------------------------------
# One fusion model, trained on an explicit record list.
# --------------------------------------------------------------------------
@torch.no_grad()
def infer(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    logits, labels, ids = [], [], []
    for batch in loader:
        out, _, _ = model(batch["features"].to(device), batch["clinical"].to(device))
        logits.append(out.squeeze(-1).cpu())
        labels.append(batch["label"][:, 1].cpu())
        ids.extend(batch["patient_id"])
    logits = torch.cat(logits)
    return torch.cat(labels).numpy(), torch.sigmoid(logits).numpy(), ids, logits


def train_model(cfg: dict, backbone: str, train_records: list[dict], seed: int,
                normalizer: FusionClinicalNormalizer, device: torch.device,
                monitor_records: list[dict] | None = None):
    """Train one FusionHead on ``train_records``; ship the final EMA weights.

    The converging recipe (mixup + frozen-feature reg + EMA) plateaus rather than
    diverging, so the final EMA is shipped without early stopping -- there is no
    held-out selection, which is what keeps the pooled-training honest. When
    ``monitor_records`` is given (the held-out CV fold) its loss/AUC curve is
    returned so convergence can be checked.
    """
    set_seed(seed)
    train_ds = FusionDataset(None, backbone, normalizer, VARIANT, patients=train_records)
    n = len(train_ds)
    bs = cfg["batch_size"]
    gen = seeded_generator(seed)
    drop_last = n % bs != 0 and n > bs
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=drop_last,
                        num_workers=0, generator=gen, worker_init_fn=seed_worker)
    mon_loader = None
    if monitor_records is not None:
        mon_ds = FusionDataset(None, backbone, normalizer, VARIANT, patients=monitor_records)
        mon_loader = DataLoader(mon_ds, batch_size=256, shuffle=False)

    from train_maskoh import WeightEMA
    model = FusionHead(
        train_ds.feature_dim, train_ds.clinical_dim, fusion=cfg["fusion"],
        hidden_dims=tuple(cfg["hidden_dims"]), attn_hidden=cfg["attn_hidden"],
        dropout=cfg["dropout"], clinical_hidden=cfg["clinical_hidden"],
        clinical_embed=cfg["clinical_embed"], feature_noise=cfg["feature_noise"],
        slice_dropout=cfg["slice_dropout"], clinical_dropout=cfg["clinical_dropout"],
        aux_head=cfg["aux_weight"] > 0,
    ).to(device)
    ema = WeightEMA(model, decay=cfg["ema_decay"])

    pos_weight = torch.tensor([train_ds.pos_weight()], device=device)
    criterion = make_loss(cfg, pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    steps_per_epoch = max(len(loader), 1)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return cfg["lr_min_ratio"] + (1 - cfg["lr_min_ratio"]) * 0.5 * (1 + np.cos(np.pi * progress))

    mixup_alpha, smoothing, aux_weight = cfg["mixup_alpha"], cfg["label_smoothing"], cfg["aux_weight"]
    mon_hist, step = [], 0
    for epoch in range(cfg["epochs"]):
        model.train()
        for batch in loader:
            for g in optimizer.param_groups:
                g["lr"] = cfg["lr"] * lr_at(step)
            feats = batch["features"].to(device)
            clin = batch["clinical"].to(device)
            labels = batch["label"][:, 1].to(device).unsqueeze(1)
            if smoothing > 0:
                labels = labels * (1 - smoothing) + 0.5 * smoothing
            if mixup_alpha > 0 and feats.size(0) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(feats.size(0), device=device)
                feats = lam * feats + (1 - lam) * feats[perm]
                clin = lam * clin + (1 - lam) * clin[perm]
                labels = lam * labels + (1 - lam) * labels[perm]
            logit, _, aux = model(feats, clin)
            loss = criterion(logit, labels)
            if aux_weight > 0 and aux is not None:
                for a in aux:
                    loss = loss + aux_weight * criterion(a, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            ema.update(model)
            step += 1

        if mon_loader is not None and (epoch % 25 == 0 or epoch == cfg["epochs"] - 1):
            my, mp, _, ml = infer(ema.module, mon_loader, device)
            mloss = F.binary_cross_entropy_with_logits(
                ml, torch.tensor(my).float(), pos_weight=pos_weight.cpu()).item()
            mauc = evaluation.compute_metrics(my, mp)["roc_auc"]
            mon_hist.append({"epoch": epoch, "loss": float(mloss), "auc": float(mauc)})

    return ema.module, mon_hist


# --------------------------------------------------------------------------
# Cross-validated out-of-fold probabilities on the train+val pool.
# --------------------------------------------------------------------------
def cross_val_oof(cfg: dict, backbones: list[str], pool: list[dict], seeds: list[int],
                  folds: int, device: torch.device):
    """Return pooled OOF probabilities (averaged over seeds and backbones) plus
    per-backbone OOF and the fold convergence curves."""
    y = pool_labels(pool)
    ids = [r["patient_id"] for r in pool]
    id_to_row = {pid: i for i, pid in enumerate(ids)}
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)

    oof = {bb: np.zeros(len(pool)) for bb in backbones}
    convergence = []
    for fold, (tr_idx, ho_idx) in enumerate(skf.split(np.zeros(len(pool)), y)):
        tr_records = [pool[i] for i in tr_idx]
        ho_records = [pool[i] for i in ho_idx]
        normalizer = FusionClinicalNormalizer.fit(tr_records)
        for bb in backbones:
            fold_probs = np.zeros(len(ho_records))
            for seed in seeds:
                model, mon = train_model(cfg, bb, tr_records, seed, normalizer, device,
                                         monitor_records=ho_records)
                hy, hp, hids, _ = infer(
                    model, DataLoader(FusionDataset(None, bb, normalizer, VARIANT,
                                                    patients=ho_records),
                                      batch_size=256, shuffle=False), device)
                # Align by patient id (order is preserved, but be explicit).
                for pid, p in zip(hids, hp):
                    fold_probs[[i for i, r in enumerate(ho_records)
                                if r["patient_id"] == pid][0]] += p
                if seed == seeds[0] and bb == backbones[0]:
                    convergence.append({"fold": fold, "backbone": bb, "history": mon})
            fold_probs /= len(seeds)
            for r, p in zip(ho_records, fold_probs):
                oof[bb][id_to_row[r["patient_id"]]] = p
        print(f"  fold {fold}: trained {len(backbones)}x{len(seeds)} models "
              f"on {len(tr_records)}, scored {len(ho_records)} held-out")

    pooled = np.mean([oof[bb] for bb in backbones], axis=0)
    return pooled, oof, y, convergence


# --------------------------------------------------------------------------
# Final ensemble on all 390, scored on test once.
# --------------------------------------------------------------------------
def final_ensemble(cfg: dict, backbones: list[str], pool: list[dict], test: list[dict],
                   seeds: list[int], device: torch.device):
    normalizer = FusionClinicalNormalizer.fit(pool)
    te_ids = [r["patient_id"] for r in test]
    id_to_row = {pid: i for i, pid in enumerate(te_ids)}
    te_y = pool_labels(test)
    per_model = []
    probs_sum = np.zeros(len(test))
    for bb in backbones:
        for seed in seeds:
            model, _ = train_model(cfg, bb, pool, seed, normalizer, device)
            ty, tp, tids, _ = infer(
                model, DataLoader(FusionDataset(None, bb, normalizer, VARIANT, patients=test),
                                  batch_size=256, shuffle=False), device)
            aligned = np.zeros(len(test))
            for pid, p in zip(tids, tp):
                aligned[id_to_row[pid]] = p
            probs_sum += aligned
            per_model.append({"backbone": bb, "seed": seed, "probs": aligned})
    return probs_sum / len(per_model), te_y, te_ids, per_model


# --------------------------------------------------------------------------
# Reporting.
# --------------------------------------------------------------------------
def evaluate(cfg, pooled_oof, oof_y, te_probs, te_y, te_ids, seed_boot=42):
    targets = evaluation.MASKOH_TARGETS
    thresholds = {
        "target": evaluation.target_threshold(oof_y, pooled_oof, targets),
        "recall_floor": evaluation.recall_threshold(oof_y, pooled_oof, cfg["recall_floor"]),
        "youden": evaluation.youden_threshold(oof_y, pooled_oof),
    }
    report = {"cv_oof_auc": float(evaluation.compute_metrics(oof_y, pooled_oof)["roc_auc"]),
              "test_auc": None, "operating_points": {}, "thresholds": {}}
    for name, thr in thresholds.items():
        boot = evaluation.bootstrap_metrics(te_y, te_probs, threshold=thr, seed=seed_boot)
        oof_pt = evaluation.compute_metrics(oof_y, pooled_oof, thr)
        report["test_auc"] = boot["roc_auc"]["estimate"]
        report["thresholds"][name] = float(thr)
        report["operating_points"][name] = {
            "threshold": float(thr),
            "cv_oof": {k: oof_pt[k] for k in ("recall", "precision", "f1", "accuracy")},
            "test": {k: boot[k]["estimate"] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")},
            "test_ci": {k: [boot[k]["ci_low"], boot[k]["ci_high"]]
                        for k in ("roc_auc", "recall", "precision", "f1", "accuracy")},
            "targets_met": evaluation.target_score(
                evaluation.compute_metrics(te_y, te_probs, thr), targets)["n_met"],
        }
    # Oracle: best point on the TEST ROC itself (peeks at labels; diagnostic only).
    oracle_thr = evaluation.target_threshold(te_y, te_probs, targets)
    oracle = evaluation.compute_metrics(te_y, te_probs, oracle_thr)
    report["oracle_test"] = {
        "threshold": float(oracle_thr),
        "targets_met": evaluation.target_score(oracle, targets)["n_met"],
        "metrics": {k: oracle[k] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")},
    }
    return report


def print_report(rep, cfg, backbones, n_pool, n_test):
    print(f"\n================ train+val CV ensemble ================")
    print(f"fusion={cfg['fusion']} aux={cfg['aux_weight']} backbones={backbones}")
    print(f"pool={n_pool} test={n_test}  CV OOF AUC {rep['cv_oof_auc']:.4f}  "
          f"test AUC {rep['test_auc']:.4f}")
    print(f"{'operating point':16s} {'thr':>6s}  {'AUC':>5s} {'acc':>5s} {'prec':>5s} "
          f"{'rec':>5s} {'f1':>5s}   met  (CV-OOF rec/prec)")
    for name, op in rep["operating_points"].items():
        t, c = op["test"], op["cv_oof"]
        print(f"{name:16s} {op['threshold']:6.3f}  {t['roc_auc']:.3f} {t['accuracy']:.3f} "
              f"{t['precision']:.3f} {t['recall']:.3f} {t['f1']:.3f}   {op['targets_met']}/5  "
              f"({c['recall']:.2f}/{c['precision']:.2f})")
    o, m = rep["oracle_test"], rep["oracle_test"]["metrics"]
    print(f"{'oracle (test!)':16s} {o['threshold']:6.3f}  {m['roc_auc']:.3f} {m['accuracy']:.3f} "
          f"{m['precision']:.3f} {m['recall']:.3f} {m['f1']:.3f}   {o['targets_met']}/5  "
          f"<- upper bound, not selectable")


def log_to_wandb(run, rep: dict, primary_op: str = "recall_floor") -> None:
    """Log one CV run's outcome to W&B: config summary, CV-OOF AUC, the test
    metrics at every operating point (+ oracle), and the per-fold held-out
    convergence curves as native line charts."""
    if run is None:
        return
    summary = {"cv/oof_auc": rep["cv_oof_auc"], "test/auc": rep["test_auc"]}
    for bb, auc in rep.get("per_backbone_oof_auc", {}).items():
        summary[f"cv/oof_auc_{bb}"] = auc
    for name, op in rep["operating_points"].items():
        t = op["test"]
        summary[f"test/{name}/threshold"] = op["threshold"]
        summary[f"test/{name}/targets_met"] = op["targets_met"]
        for k in ("roc_auc", "accuracy", "precision", "recall", "f1"):
            summary[f"test/{name}/{k}"] = t[k]
        for k in ("recall", "precision"):
            summary[f"cv_oof/{name}/{k}"] = op["cv_oof"][k]
    o, m = rep["oracle_test"], rep["oracle_test"]["metrics"]
    summary["oracle/targets_met"] = o["targets_met"]
    for k in ("roc_auc", "accuracy", "precision", "recall", "f1"):
        summary[f"oracle/{k}"] = m[k]
    # Headline metrics at the primary (recall-floor) operating point.
    if primary_op in rep["operating_points"]:
        pt = rep["operating_points"][primary_op]["test"]
        for k in ("roc_auc", "accuracy", "precision", "recall", "f1"):
            summary[f"headline/{k}"] = pt[k]
        summary["headline/targets_met"] = rep["operating_points"][primary_op]["targets_met"]
    run.log(summary)
    for key, value in summary.items():
        run.summary[key] = value

    # Per-fold held-out convergence curves (first backbone), overlaid by fold.
    try:
        for entry in rep.get("convergence", []):
            fold, bb = entry["fold"], entry["backbone"]
            for h in entry["history"]:
                run.log({"cv_epoch": h["epoch"],
                         f"cv/fold{fold}_val_loss": h["loss"],
                         f"cv/fold{fold}_val_auc": h["auc"]})
    except Exception as error:
        print(f"[wandb] could not log convergence curves ({error})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fusion", default="concat",
                   choices=("image", "clinical", "concat", "film", "late"))
    p.add_argument("--aux-weight", type=float, default=0.3)
    p.add_argument("--backbones", nargs="+", default=["dinov3-base", "dinov3-small", "google-32"])
    p.add_argument("--cv-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--final-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--cv-epochs", type=int, default=None,
                   help="Override epochs for the CV folds only (default: same as --epochs).")
    p.add_argument("--recall-floor", type=float, default=0.80)
    p.add_argument("--loss", choices=("bce", "focal", "asymmetric"), default=None)
    p.add_argument("--pos-weight-scale", type=float, default=None)
    p.add_argument("--tag", default="cv")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-wandb", dest="wandb", action="store_false", default=True)
    p.add_argument("--wandb-name", default=None)
    args = p.parse_args()

    cfg = default_cfg()
    cfg["fusion"] = args.fusion
    cfg["aux_weight"] = args.aux_weight
    cfg["recall_floor"] = args.recall_floor
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.loss is not None:
        cfg["loss"] = args.loss
    if args.pos_weight_scale is not None:
        cfg["pos_weight_scale"] = args.pos_weight_scale
    cv_cfg = dict(cfg)
    if args.cv_epochs is not None:
        cv_cfg["epochs"] = args.cv_epochs

    clinical = "clinical" if args.fusion != "image" else "imageonly"
    run_name = args.wandb_name or f"cv-{'-'.join(args.backbones)}-{args.fusion}-{clinical}"
    run = wandb_logging.start_run(
        name=run_name,
        config={"fusion": args.fusion, "aux_weight": args.aux_weight,
                "backbones": args.backbones, "cv_seeds": args.cv_seeds,
                "final_seeds": args.final_seeds, "folds": args.folds,
                "recall_floor": args.recall_floor, "epochs": cfg["epochs"],
                "cv_epochs": cv_cfg["epochs"], "loss": cfg["loss"],
                "pos_weight_scale": cfg["pos_weight_scale"], "clinical": clinical},
        tags=["maskoh", "cv-recall", args.fusion, clinical, *args.backbones, args.tag],
        enabled=args.wandb)

    device = torch.device(args.device)
    pool = load_records("train") + load_records("val")
    test = load_records("test")
    y = pool_labels(pool)
    print(f"pool (train+val) = {len(pool)} patients, {int(y.sum())} positive; "
          f"test = {len(test)}, {int(pool_labels(test).sum())} positive")
    print(f"backbones={args.backbones}  folds={args.folds}  "
          f"cv_seeds={args.cv_seeds} (ep {cv_cfg['epochs']})  "
          f"final_seeds={args.final_seeds} (ep {cfg['epochs']})")

    t0 = time.time()
    print("\n[1/2] cross-validating on the pool for the operating point ...")
    pooled_oof, oof_by_bb, oof_y, convergence = cross_val_oof(
        cv_cfg, args.backbones, pool, args.cv_seeds, args.folds, device)

    print("\n[2/2] training the final ensemble on all 390, scoring test once ...")
    te_probs, te_y, te_ids, per_model = final_ensemble(
        cfg, args.backbones, pool, test, args.final_seeds, device)

    rep = evaluate(cfg, pooled_oof, oof_y, te_probs, te_y, te_ids)
    rep["config"] = {"fusion": args.fusion, "aux_weight": args.aux_weight,
                     "backbones": args.backbones, "cv_seeds": args.cv_seeds,
                     "final_seeds": args.final_seeds, "folds": args.folds,
                     "recall_floor": args.recall_floor, "epochs": cfg["epochs"],
                     "cv_epochs": cv_cfg["epochs"], "loss": cfg["loss"],
                     "pos_weight_scale": cfg["pos_weight_scale"]}
    rep["per_backbone_oof_auc"] = {
        bb: float(evaluation.compute_metrics(oof_y, oof_by_bb[bb])["roc_auc"])
        for bb in args.backbones}
    rep["convergence"] = convergence
    rep["train_seconds"] = round(time.time() - t0, 1)

    print_report(rep, cfg, args.backbones, len(pool), len(test))
    print("\nper-backbone CV-OOF AUC:", {k: round(v, 3) for k, v in rep["per_backbone_oof_auc"].items()})

    out_dir = Path(args.output_dir) if args.output_dir else paths.RESULTS_ROOT / "maskoh"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    np.savez(out_dir / f"cv_predictions_{tag}.npz",
             test_ids=np.array(te_ids), test_y=te_y, test_probs=te_probs,
             oof_y=oof_y, oof_probs=pooled_oof,
             oof_ids=np.array([r["patient_id"] for r in pool]))
    with open(out_dir / f"cv_report_{tag}.json", "w") as h:
        json.dump(rep, h, indent=1, default=float)
    print(f"\nwrote {out_dir / f'cv_report_{tag}.json'}  ({rep['train_seconds']}s)")

    log_to_wandb(run, rep)
    wandb_logging.finish(run)


if __name__ == "__main__":
    main()
