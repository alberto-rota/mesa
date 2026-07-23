"""
Validation-only hyperparameter search for the image-only maskoh head.

The single lesson this pipeline keeps teaching (see the project memory) is that
single-seed comparisons are noise: the training is chaotic enough that a config
can look best on one seed and worst on the next. So every config here is trained
on >= 3 seeds and ranked by the *mean* validation target score -- how close the
recall-floor operating point comes, on validation, to clearing all five study
targets at once. Nothing on the test set is ever used to choose a config; the
test metrics are recorded only so the winner can be reported without a second
training run.

The grid focuses on the levers that move the operating point rather than the
AUC (which is close to its image-only ceiling): the soft-AUC ranking weight
that sharpens the ROC, weight decay, and the backbone. Config x seed is
embarrassingly parallel, so ``--shard k --num-shards N`` lets N GPUs each take a
slice; ``merge`` combines the shard files and prints the ranking.

Usage (4 GPUs):
    for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$k python search_maskoh.py run \
        --shard $k --num-shards 4 --seeds 42 1 2 --epochs 200 & done; wait
    python search_maskoh.py merge
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import paths
from train_maskoh import default_cfg, train_one


def build_grid() -> list[dict]:
    """The search space. Each dict overrides ``default_cfg``."""
    backbones = ["dinov3-small", "dinov3-base"]
    auc_weights = [0.0, 0.5, 1.0]
    weight_decays = [3e-4, 1e-3]
    grid = []
    for backbone, auc_w, wd in itertools.product(backbones, auc_weights, weight_decays):
        grid.append({"backbone": backbone, "auc_loss_weight": auc_w, "weight_decay": wd})
    return grid


def run_shard(shard: int, num_shards: int, seeds: list[int], epochs: int,
              batch_size: int, recall_floor: float, out_dir: Path,
              device: torch.device) -> None:
    grid = build_grid()
    mine = [c for i, c in enumerate(grid) if i % num_shards == shard]
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "runs"
    rows = []
    for j, override in enumerate(mine):
        backbone = override["backbone"]
        cfg = default_cfg()
        cfg.update({
            "epochs": epochs, "batch_size": batch_size, "label_smoothing": 0.1,
            "mixup_alpha": 0.0, "recall_floor": recall_floor,
            "op_point": "recall_floor", "select_metric": "val_target",
            "warmup_epochs": max(10, epochs // 20), "eval_every": 5,
            "bootstrap_iterations": 1000, "tag": "search",
        })
        cfg.update({k: v for k, v in override.items() if k != "backbone"})

        seed_results = []
        for seed in seeds:
            res = train_one(cfg, backbone, seed, device, scratch,
                            use_wandb=False, log_inputs=False)
            seed_results.append(res)
        row = _summarise(override, cfg, seed_results)
        rows.append(row)
        print(f"[shard {shard}] {j + 1}/{len(mine)}  {row['label']:40s}  "
              f"val n_met {row['val_n_met']:.2f}  gap {row['val_gap']:.3f}  "
              f"| test rf AUC {row['test_rf']['roc_auc']:.3f} "
              f"rec {row['test_rf']['recall']:.3f} prec {row['test_rf']['precision']:.3f}")

    with open(out_dir / f"shard_{shard}.json", "w") as h:
        json.dump(rows, h, indent=1, default=float)


def _summarise(override: dict, cfg: dict, seed_results: list[dict]) -> dict:
    def mean(fn):
        return float(np.mean([fn(r) for r in seed_results]))

    label = (f"{override['backbone']}|auc{override['auc_loss_weight']}"
             f"|wd{override['weight_decay']:.0e}")
    return {
        "label": label,
        "override": override,
        "seeds": [r["seed"] for r in seed_results],
        # Ranking key: validation only.
        "val_n_met": mean(lambda r: r["val_target_score"]["n_met"]),
        "val_gap": mean(lambda r: r["val_target_score"]["total_gap"]),
        "val_auc": mean(lambda r: r["best_val_auc"]),
        # Reported, never used to select.
        "test_youden": {k: mean(lambda r: r["op_metrics"]["youden"][k])
                        for k in ("roc_auc", "accuracy", "precision", "recall", "f1")},
        "test_rf": {k: mean(lambda r: r["op_metrics"]["recall_floor"][k])
                    for k in ("roc_auc", "accuracy", "precision", "recall", "f1")},
    }


def merge(out_dir: Path) -> None:
    rows = []
    for f in sorted(out_dir.glob("shard_*.json")):
        rows.extend(json.load(open(f)))
    # Rank by validation: most targets met, then smallest composite gap, then AUC.
    rows.sort(key=lambda r: (-r["val_n_met"], r["val_gap"], -r["val_auc"]))
    with open(out_dir / "ranking.json", "w") as h:
        json.dump(rows, h, indent=1, default=float)

    print(f"\n=== search ranking ({len(rows)} configs, by validation target score) ===")
    print(f"{'rank':>4}  {'config':40s}  {'val n_met':>9} {'val gap':>8} {'val AUC':>8}  "
          f"| {'test AUC':>8} {'test rec':>8} {'test prec':>9} {'test f1':>8}")
    for i, r in enumerate(rows):
        t = r["test_rf"]
        print(f"{i + 1:>4}  {r['label']:40s}  {r['val_n_met']:>9.2f} {r['val_gap']:>8.3f} "
              f"{r['val_auc']:>8.3f}  | {t['roc_auc']:>8.3f} {t['recall']:>8.3f} "
              f"{t['precision']:>9.3f} {t['f1']:>8.3f}")
    if rows:
        print(f"\nwinner (validation): {rows[0]['label']}  override={rows[0]['override']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--num-shards", type=int, default=1)
    r.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    r.add_argument("--epochs", type=int, default=200)
    r.add_argument("--batch-size", type=int, default=256)
    r.add_argument("--recall-floor", type=float, default=0.85)
    r.add_argument("--out-dir", default=None)
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    m = sub.add_parser("merge")
    m.add_argument("--out-dir", default=None)

    args = p.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else paths.RESULTS_ROOT / "maskoh_search"
    if args.cmd == "run":
        run_shard(args.shard, args.num_shards, args.seeds, args.epochs,
                  args.batch_size, args.recall_floor, out_dir, torch.device(args.device))
    else:
        merge(out_dir)


if __name__ == "__main__":
    main()
