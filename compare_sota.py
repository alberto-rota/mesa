"""State-of-the-art comparison: our maskoh method vs clinical / radiomics / 3D-CNN.

Everything is evaluated on the same held-out test (75 patients, 28 positive).
The tabular / radiomics baselines are rerun under our exact CV protocol
(`baselines_cv.py`: 390 pool, same folds, refit-on-390 for test), so they are
paired with ours on both the test and the 390-patient OOF. The 3D-CNN SOTA
(densenet121 / resnet18 / resnet50) keeps its published test predictions
(same 75 patients) -- valid for the test bootstrap and DeLong, but it has no
390-OOF (retraining a 3D CNN under CV was out of scope), so it appears in the
test comparison only.

For every method: bootstrap median [95% CI] on test (n=75) and, where available,
OOF (n=390) -- AUC/accuracy/precision/recall/F1 at the recall-floor (>=0.80)
operating point chosen blind on that method's OOF (CNN: its saved val-Youden
threshold). Plus a paired DeLong test vs our primary method (multi-backbone CV
ensemble) with Holm correction, on the test and on the OOF.
"""
import json

import numpy as np

import evaluation
import paths

METRICS = ["roc_auc", "accuracy", "precision", "recall", "f1"]
N_BOOT, SEED, RECALL_FLOOR = 2000, 42, 0.80
BC = paths.RESULTS_ROOT / "baselines_cv"
BL = paths.RESULTS_ROOT / "baselines"
MK = paths.RESULTS_ROOT / "maskoh"
PRIMARY = "Ours: multi-backbone CV ensemble"


def boot(y, p, thr, n=N_BOOT, seed=SEED):
    y = np.asarray(y).astype(int); p = np.asarray(p).astype(float)
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in METRICS}
    for _ in range(n):
        idx = evaluation._stratified_resample(y, rng)
        s = evaluation.compute_metrics(y[idx], p[idx], thr)
        for m in METRICS:
            draws[m].append(s[m])
    out = {}
    for m in METRICS:
        v = np.asarray(draws[m], float); v = v[np.isfinite(v)]
        out[m] = (float(np.median(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return out


def holm(pairs):
    order = sorted(pairs, key=lambda kv: kv[1])
    m = len(order); adj = {}; running = 0.0
    for i, (k, p) in enumerate(order):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def load_methods():
    """Each method -> dict with test/oof ids, labels, scores, threshold, group."""
    M = {}
    idx = json.load(open(BC / "index.json"))
    for fam in ("clinical", "radiomics", "radiomics+clinical"):
        arms = {a: v for a, v in idx.items() if v["family"] == fam}
        best = max(arms, key=lambda a: arms[a]["oof_auc"])
        d = np.load(BC / f"cv_predictions_{best}.npz", allow_pickle=True)
        thr = float(evaluation.recall_threshold(d["oof_y"], d["oof_probs"], RECALL_FLOOR))
        M[f"{fam} ({best.split('__')[1]})"] = dict(
            test_ids=d["test_ids"].astype(str), test_y=d["test_y"], test_p=d["test_probs"],
            oof_ids=d["oof_ids"].astype(str), oof_y=d["oof_y"], oof_p=d["oof_probs"],
            thr=thr, group="baseline")
    for arch in ("densenet121", "resnet18", "resnet50"):
        cv = BC / f"cv_predictions_cnn3d-{arch}.npz"
        if cv.is_file():
            # Matched CV protocol: OOF + refit-on-390 test, recall-floor threshold.
            d = np.load(cv, allow_pickle=True)
            thr = float(evaluation.recall_threshold(d["oof_y"], d["oof_probs"], RECALL_FLOOR))
            M[f"3D-CNN {arch}"] = dict(
                test_ids=d["test_ids"].astype(str), test_y=d["test_y"], test_p=d["test_probs"],
                oof_ids=d["oof_ids"].astype(str), oof_y=d["oof_y"], oof_p=d["oof_probs"],
                thr=thr, group="baseline")
        else:
            # Fall back to the published train-only test predictions (test only).
            d = np.load(BL / f"predictions_cnn3d-{arch}__ctxmask__seed42.npz", allow_pickle=True)
            M[f"3D-CNN {arch}"] = dict(
                test_ids=d["patient_ids"].astype(str), test_y=d["y_true"], test_p=d["y_score"],
                oof_ids=None, oof_y=None, oof_p=None, thr=float(d["threshold"]), group="baseline")
    for label, tag in [(PRIMARY, "cv_trainval_multibb"),
                       ("Ours: dinov3-base + clinical", "cv_dinov3-base_clinical")]:
        d = np.load(MK / f"cv_predictions_{tag}.npz", allow_pickle=True)
        thr = float(evaluation.recall_threshold(d["oof_y"], d["oof_probs"], RECALL_FLOOR))
        M[label] = dict(
            test_ids=d["test_ids"].astype(str), test_y=d["test_y"], test_p=d["test_probs"],
            oof_ids=d["oof_ids"].astype(str), oof_y=d["oof_y"], oof_p=d["oof_probs"],
            thr=thr, group="ours")
    return M


def paired(prim, other, ids_key, y_key, p_key):
    """Return (y, p_primary, p_other) aligned over shared patient ids."""
    p_map = {i: s for i, s in zip(other[ids_key], other[p_key])}
    y_map = {i: yy for i, yy in zip(prim[ids_key], prim[y_key])}
    s_map = {i: s for i, s in zip(prim[ids_key], prim[p_key])}
    shared = [i for i in prim[ids_key] if i in p_map]
    y = np.array([y_map[i] for i in shared])
    pa = np.array([s_map[i] for i in shared])
    pb = np.array([p_map[i] for i in shared])
    return y, pa, pb


def main():
    M = load_methods()
    boots = {}
    for lbl, d in M.items():
        b = {"test": boot(d["test_y"], d["test_p"], d["thr"])}
        if d["oof_ids"] is not None:
            b["oof"] = boot(d["oof_y"], d["oof_p"], d["thr"])
        boots[lbl] = b

    def table(src, title, n, npos):
        print(f"\n### {title}  (n={n}, {npos} pos) -- median [95% CI], recall-floor point\n")
        print("| method | AUC | accuracy | precision | recall | F1 |")
        print("|---|---|---|---|---|---|")
        for lbl, d in M.items():
            if src not in boots[lbl]:
                continue
            b = boots[lbl][src]
            cells = " | ".join(f"{b[m][0]:.3f} [{b[m][1]:.2f}-{b[m][2]:.2f}]" for m in METRICS)
            name = f"**{lbl}**" if d["group"] == "ours" else lbl
            print(f"| {name} | {cells} |")

    table("test", "Held-out TEST", 75, 28)
    table("oof", "CV out-of-fold (internal)", 390, 134)

    def delong(src, ids_key, y_key, p_key, title):
        prim = M[PRIMARY]
        rows, raw = [], []
        for lbl, d in M.items():
            if d["group"] == "ours" or d[ids_key] is None:
                continue
            y, pa, pb = paired(prim, d, ids_key, y_key, p_key)
            res = evaluation.delong_roc_test(y, pa, pb)
            rows.append((lbl, res)); raw.append((lbl, res["p_value"]))
        adj = holm(raw)
        print(f"\n### DeLong vs {PRIMARY} -- {title}\n")
        print("| baseline | AUC ours | AUC base | dAUC | z | p | p(Holm) | sig |")
        print("|---|---|---|---|---|---|---|---|")
        for lbl, res in sorted(rows, key=lambda r: r[1]["p_value"]):
            sig = "*" if adj[lbl] < 0.05 else ""
            print(f"| {lbl} | {res['auc_a']:.3f} | {res['auc_b']:.3f} | "
                  f"{res['auc_difference']:+.3f} | {res['z']:.2f} | {res['p_value']:.3f} | "
                  f"{adj[lbl]:.3f} | {sig} |")
        return {lbl: {**res, "p_holm": adj[lbl]} for lbl, res in rows}

    stats = {
        "test": delong("test", "test_ids", "test_y", "test_p", "held-out test (n=75)"),
        "oof": delong("oof", "oof_ids", "oof_y", "oof_p", "CV out-of-fold (n=390)"),
    }

    dump = {"bootstrap": {lbl: {src: {m: boots[lbl][src][m] for m in METRICS}
                                for src in boots[lbl]} for lbl in M},
            "delong_vs_primary": stats, "primary": PRIMARY, "recall_floor": RECALL_FLOOR}
    json.dump(dump, open(MK / "sota_comparison.json", "w"), indent=1, default=float)
    print(f"\nwrote {MK / 'sota_comparison.json'}")


if __name__ == "__main__":
    main()
