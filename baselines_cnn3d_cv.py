"""Re-run the 3D-CNN SOTA baselines under the maskoh CV protocol.

`baselines_cnn3d.py` trains on train-only (326) with val early-stopping -- not
paired with the maskoh CV result (390 pool, 5-fold OOF, refit-on-390 test), so
the 3D-CNNs had no 390-patient OOF and could only enter the underpowered n=75
DeLong. This reruns DenseNet121 / ResNet18 / ResNet50 (ctxmask, 128^3, image +
clinical) under that identical protocol -- same 390 pool, same
StratifiedKFold(5, seed 0), same 75 test -- producing OOF + test predictions in
the maskoh npz layout so a paired DeLong on n=390 is valid.

Early stopping: a 3D-CNN needs a held-out selection signal, and the maskoh head
does not (it ships a fixed-schedule EMA). To stay faithful to how the CNN
baseline was *originally* selected (train -> val -> early stop) without leaking,
each fold carves a stratified inner-validation split (15%) from its own training
records for early stopping; the held-out fold (the OOF target) is never used for
selection. The final model refits with the same inner-val recipe and scores test
once.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

import evaluation
import paths
from baselines_cnn3d import build_network, collate_downsample, infer
from pcs_dataset import PCSDataset, fit_normalizer
from seeding import seed_worker, seeded_generator, set_seed
from train_maskoh_cv import load_records, pool_labels


def make_ds(records, variant, normalizer, is_training, tmp, name):
    path = Path(tmp) / f"{name}.json"
    json.dump({"split": name, "patients": records}, open(path, "w"))
    return PCSDataset(manifest=path, input_variant=variant, clinical_normalizer=normalizer,
                      use_clinical=True, is_training=is_training)


def inner_split(records, y, frac, seed):
    """Stratified inner train/val split of a fold's training records."""
    rng = np.random.default_rng(seed)
    val_idx = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        k = max(1, int(round(frac * len(idx))))
        val_idx.extend(idx[:k].tolist())
    val_set = set(val_idx)
    tr = [records[i] for i in range(len(records)) if i not in val_set]
    va = [records[i] for i in val_idx]
    return tr, va


def train_predict(arch, train_records, target_records, variant, seed, device,
                  epochs, patience, batch_size, lr, num_workers, tmp, tag):
    """Train on train_records (inner-val early stop) and predict target_records.
    Returns (target_ids, target_probs)."""
    set_seed(seed)
    y_tr = pool_labels(train_records)
    inner_tr, inner_va = inner_split(train_records, y_tr, frac=0.15, seed=seed)
    normalizer = fit_normalizer(inner_tr)

    ds_tr = make_ds(inner_tr, variant, normalizer, True, tmp, f"{tag}_tr")
    ds_va = make_ds(inner_va, variant, normalizer, False, tmp, f"{tag}_va")
    ds_tg = make_ds(target_records, variant, normalizer, False, tmp, f"{tag}_tg")

    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True,
                           num_workers=num_workers, collate_fn=collate_downsample,
                           generator=seeded_generator(seed), worker_init_fn=seed_worker,
                           pin_memory=True)
    loader_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, collate_fn=collate_downsample)
    loader_tg = DataLoader(ds_tg, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, collate_fn=collate_downsample)

    model = build_network(arch, ds_tr.clinical_dim).to(device)
    pos_weight = torch.tensor([ds_tr.pos_weight()], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best = {"auc": -np.inf, "state": None}
    stale = 0
    for epoch in range(epochs):
        model.train()
        for batch in loader_tr:
            optimizer.zero_grad(set_to_none=True)
            clinical = batch["clinical_features"].to(device)
            labels = batch["label"][:, 1].to(device).unsqueeze(1)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(batch["image"].to(device), clinical)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        vy, vp, _ = infer(model, loader_va, device, True)
        vauc = float(evaluation.compute_metrics(vy, vp)["roc_auc"])
        if vauc > best["auc"]:
            best = {"auc": vauc, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    ty, tp, tids = infer(model, loader_tg, device, True)
    return tids, tp, ty, best.get("epoch", -1), best["auc"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--architecture", required=True, choices=["resnet18", "resnet50", "densenet121"])
    p.add_argument("--variant", default="ctxmask")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)

    pool = load_records("train") + load_records("val")
    test = load_records("test")
    y = pool_labels(pool)
    ids = [str(r["patient_id"]) for r in pool]
    id_to_row = {pid: i for i, pid in enumerate(ids)}
    print(f"[{args.architecture}] pool={len(pool)} ({int(y.sum())} pos) test={len(test)} "
          f"({int(pool_labels(test).sum())} pos) folds={args.folds}", flush=True)

    t0 = time.time()
    oof = np.zeros(len(pool))
    with tempfile.TemporaryDirectory() as tmp:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
        for fold, (tr_idx, ho_idx) in enumerate(skf.split(np.zeros(len(pool)), y)):
            tr = [pool[i] for i in tr_idx]
            ho = [pool[i] for i in ho_idx]
            hids, hp, _, ep, va = train_predict(
                args.architecture, tr, ho, args.variant, args.seed, device,
                args.epochs, args.patience, args.batch_size, args.learning_rate,
                args.num_workers, tmp, f"f{fold}")
            for pid, prob in zip(hids, hp):
                oof[id_to_row[str(pid)]] = prob
            print(f"  fold {fold}: best_ep {ep} inner-val AUC {va:.3f} -> "
                  f"scored {len(ho)} held-out ({time.time()-t0:.0f}s)", flush=True)

        # Final model on all 390, scored on test once.
        tids, tp, ty, ep, va = train_predict(
            args.architecture, pool, test, args.variant, args.seed, device,
            args.epochs, args.patience, args.batch_size, args.learning_rate,
            args.num_workers, tmp, "final")

    oof_auc = float(evaluation.compute_metrics(y, oof)["roc_auc"])
    test_auc = float(evaluation.compute_metrics(ty, tp)["roc_auc"])
    print(f"[{args.architecture}] OOF-AUC {oof_auc:.3f}  test-AUC {test_auc:.3f}  "
          f"({time.time()-t0:.0f}s)", flush=True)

    out_dir = paths.RESULTS_ROOT / "baselines_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"cv_predictions_cnn3d-{args.architecture}.npz",
             oof_ids=np.array(ids), oof_y=y, oof_probs=oof,
             test_ids=np.array([str(i) for i in tids]), test_y=ty, test_probs=tp)
    idx_path = out_dir / "cnn3d_index.json"
    idx = json.load(open(idx_path)) if idx_path.is_file() else {}
    idx[f"cnn3d-{args.architecture}"] = {"oof_auc": oof_auc, "test_auc": test_auc}
    json.dump(idx, open(idx_path, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
