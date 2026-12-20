"""Aggregate the runs: per-run metrics, mean ± std over seeds, per-class AP and paired bootstrap.

Usage
-----
    python scripts/summarize.py --runs runs --out results [--bootstrap 300]

Reads <runs>/*/final.json (and test_preds.pt for the bootstrap) and writes
    results/runs.csv           one row per run (Faster R-CNN and YOLOv8)
    results/summary.csv        mean ± std over seeds for each Faster R-CNN variant
    results/per_class.csv      AP@50:95 and AP@50 per class, mean over seeds
    results/bootstrap.json     95% paired bootstrap CI of the difference with E1, per seed
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch

CLASSES = ["Wings", "Cibarium", "GMale", "Gfemele", "Head", "Pharynx", "Sandfly"]
METRICS = ["mAP50", "mAP50_95", "mAP75", "macro_P", "macro_R", "macro_F1"]


def mapv(preds, gts):
    from torchmetrics.detection import MeanAveragePrecision
    m = MeanAveragePrecision(iou_type="bbox"); m.update(preds, gts); r = m.compute()
    return np.array([float(r["map_50"]), float(r["map"]), float(r["map_75"])]) * 100


def bootstrap(runs, seed, n, rng_seed=0):
    def load(name):
        d = torch.load(os.path.join(runs, f"{name}_s{seed}", "test_preds.pt"), weights_only=False)
        return d["preds"], d["gts"]
    names = ["E1_baseline", "E2_cbam", "E3_focal", "E4_adaptive", "E5_full"]
    if not all(os.path.exists(os.path.join(runs, f"{x}_s{seed}", "test_preds.pt")) for x in names):
        return None
    P = {x: load(x) for x in names}; g = P["E1_baseline"][1]; k = len(g)
    full = {x: mapv(P[x][0], g) for x in names}
    rng = np.random.default_rng(rng_seed); D = {x: [] for x in names[1:]}
    for _ in range(n):
        idx = rng.integers(0, k, k); gg = [g[i] for i in idx]
        e1 = mapv([P["E1_baseline"][0][i] for i in idx], gg)
        for x in names[1:]:
            D[x].append(mapv([P[x][0][i] for i in idx], gg) - e1)
    out = {}
    for x in names[1:]:
        a = np.array(D[x]); pt = full[x] - full["E1_baseline"]
        out[x] = {m: [round(float(pt[j]), 2), round(float(np.percentile(a[:, j], 2.5)), 2),
                      round(float(np.percentile(a[:, j], 97.5)), 2)] for j, m in enumerate(["mAP50", "mAP50_95", "mAP75"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--bootstrap", type=int, default=0, help="Number of bootstrap resamples (0 = skip)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, pc = [], []
    for f in sorted(glob.glob(os.path.join(a.runs, "*", "final.json"))):
        r = json.load(open(f)); tag = os.path.basename(os.path.dirname(f))
        m = re.match(r"(.+)_s(\d+)$", tag)
        name, seed = m.group(1), int(m.group(2))
        rows.append(dict(model=name, seed=seed, **{k: round(100 * r[k], 2) for k in METRICS},
                         params_M=round(r.get("params_M", float("nan")), 2)))
        for c in range(1, 8):
            pc.append(dict(model=name, seed=seed, cls=CLASSES[c - 1],
                           AP50_95=100 * r["AP50_95_per_class"].get(str(c), float("nan")),
                           AP50=100 * r["AP50_per_class"].get(str(c), float("nan"))))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    fr = df[df.model.str.startswith("E")]
    summ = fr.groupby("model")[METRICS].agg(["mean", "std"]).round(2)
    summ.to_csv(os.path.join(a.out, "summary.csv")); print(summ)
    pcd = pd.DataFrame(pc).groupby(["model", "cls"])[["AP50_95", "AP50"]].mean().round(1).unstack("cls")
    pcd.to_csv(os.path.join(a.out, "per_class.csv"))
    if a.bootstrap:
        bs = {s: bootstrap(a.runs, s, a.bootstrap) for s in sorted(fr.seed.unique())}
        json.dump({str(k): v for k, v in bs.items() if v}, open(os.path.join(a.out, "bootstrap.json"), "w"), indent=1)
        print("bootstrap written for seeds", [k for k, v in bs.items() if v])


if __name__ == "__main__":
    main()
