"""Train and evaluate the Faster R-CNN ablation variants (E1-E5) for one or several seeds.

Usage
-----
    python scripts/train_frcnn.py --data data/phlebotomes_v1 --out runs --exp all --seeds 0 1 2
    python scripts/train_frcnn.py --data data/phlebotomes_v1 --out runs --exp E3_focal --seeds 2 --time-budget-h 4.5

Each run writes to <out>/<exp>_s<seed>/:
    history.json    per-epoch losses, validation mAP, class weights, CBAM gates
    best.pt         weights with the best validation mAP@50:95
    last.pt         checkpoint for resuming (deleted at the end)
    final.json      test metrics of best.pt (COCO mAP, per-class AP, P/R/F1, parameters)
    test_preds.pt   test predictions and ground truth (for bootstrap and figures)

A finished run (final.json present) is skipped; an interrupted run resumes from last.pt.
With --time-budget-h the script stops cleanly before an epoch that would not fit
(useful for Kaggle sessions); run it again to continue.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import sandfly_frcnn as S  # noqa: E402

# Configuration used for every run of the article (Table 2)
CFG = dict(epochs=24, batch_size=4, lr=0.005, momentum=0.9, weight_decay=1e-4, warmup_iters=500,
           min_size=800, max_size=1333, trainable_layers=3, gamma=2.0,
           adaptive=dict(momentum=0.9, beta=1.0, w_min=0.5, w_max=3.0, warmup_iters=200),
           eval_every=2, num_workers=2, amp=True)
ABLATION = ["E1_baseline", "E2_cbam", "E3_focal", "E4_adaptive", "E5_full"]
NUM_CLASSES = 7


class TimeUp(Exception):
    pass


def build(name, verbose=True):
    return S.build_model(NUM_CLASSES, gamma=CFG["gamma"], min_size=CFG["min_size"], max_size=CFG["max_size"],
                         trainable_layers=CFG["trainable_layers"], adaptive_kwargs=CFG["adaptive"],
                         verbose=verbose, **S.EXPERIMENTS[name])


def loaders(root, seed):
    g = torch.Generator(); g.manual_seed(seed)
    tr = S.YoloDetectionDataset(root, "train", train=True)
    va = S.YoloDetectionDataset(root, "valid")
    te = S.YoloDetectionDataset(root, "test")
    kw = dict(collate_fn=S.collate, num_workers=CFG["num_workers"], pin_memory=True)
    return (DataLoader(tr, CFG["batch_size"], shuffle=True, generator=g, drop_last=True, **kw),
            DataLoader(va, 2, shuffle=False, **kw), DataLoader(te, 2, shuffle=False, **kw))


def run(name, seed, args, device, t_start):
    tag = f"{name}_s{seed}"; rdir = os.path.join(args.out, tag); os.makedirs(rdir, exist_ok=True)
    if os.path.exists(f"{rdir}/final.json"):
        print("✓ already done:", tag); return
    S.set_seed(seed)
    model = build(name).to(device)
    tr, va, te = loaders(args.data, seed)
    opt = S.make_optimizer(model, CFG["lr"], CFG["momentum"], CFG["weight_decay"])
    sched = S.make_scheduler(opt, CFG["epochs"] * len(tr), CFG["warmup_iters"])
    use_amp = CFG["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    hist, best, start = [], -1.0, 0
    if os.path.exists(f"{rdir}/last.pt"):
        ck = torch.load(f"{rdir}/last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if scaler and ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        hist, best, start = ck["hist"], ck["best"], ck["epoch"] + 1
        print(f"↻ resuming {tag} at epoch {start + 1}")
    for ep in range(start, CFG["epochs"]):
        if args.time_budget_h:
            left_h = args.time_budget_h - (time.time() - t_start) / 3600
            recent = [h["time_s"] for h in hist[-3:]] or [20 * 60]
            if (np.mean(recent) * 1.15 + 300) / 3600 > left_h:
                raise TimeUp(f"{tag}: stopping before epoch {ep + 1} ({left_h:.2f} h left)")
        t0 = time.time()
        log = S.train_one_epoch(model, tr, opt, sched, device, scaler, use_amp, log_every=200)
        log.update(epoch=ep, time_s=time.time() - t0)
        if (ep + 1) % CFG["eval_every"] == 0 or ep == CFG["epochs"] - 1:
            vres, _, _ = S.evaluate(model, va, device, NUM_CLASSES)
            log.update(val_mAP50=vres["mAP50"], val_mAP50_95=vres["mAP50_95"])
            if vres["mAP50_95"] > best:
                best = vres["mAP50_95"]; torch.save(model.state_dict(), f"{rdir}/best.pt")
        hist.append(log)
        print(f"[{tag}] ep {ep + 1}/{CFG['epochs']} loss {log['loss']:.4f} val mAP50:95 {log.get('val_mAP50_95', float('nan')):.4f} "
              f"w={np.round(log['class_weights'][1:], 2).tolist()} gates={np.round(log['cbam_gates'], 3).tolist()}")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict() if scaler else None, hist=hist, best=best, epoch=ep), f"{rdir}/last.pt")
        json.dump(hist, open(f"{rdir}/history.json", "w"), indent=1)
    model.load_state_dict(torch.load(f"{rdir}/best.pt", map_location=device))
    res, preds, gts = S.evaluate(model, te, device, NUM_CLASSES)
    res.update(S.count_params(model))
    res.update(name=name, seed=seed, best_val_mAP50_95=best,
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               train_time_h=sum(h["time_s"] for h in hist) / 3600)
    torch.save(dict(preds=preds, gts=gts), f"{rdir}/test_preds.pt")
    json.dump(res, open(f"{rdir}/final.json", "w"), indent=2)
    os.remove(f"{rdir}/last.pt")
    print(f"■ {tag}: test mAP50 {res['mAP50']:.4f} | mAP50:95 {res['mAP50_95']:.4f} | mAP75 {res['mAP75']:.4f} | F1 {res['macro_F1']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Folder prepared by prepare_data.py")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--exp", nargs="+", default=["all"], help="E1_baseline ... E5_full (or E6-E8, X1), or 'all' for E1-E5")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--time-budget-h", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="Override the number of epochs (tests only)")
    ap.add_argument("--num-workers", type=int, default=None)
    args = ap.parse_args()
    if args.epochs: CFG["epochs"] = args.epochs
    if args.num_workers is not None: CFG["num_workers"] = args.num_workers
    exps = ABLATION if args.exp == ["all"] else args.exp
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(CFG=CFG, data=os.path.abspath(args.data)), open(os.path.join(args.out, "config.json"), "w"), indent=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    try:
        for seed in args.seeds:
            for name in exps:
                run(name, seed, args, device, t_start)
                if device.type == "cuda": torch.cuda.empty_cache()
        print("✅ all requested runs are finished")
    except TimeUp as e:
        print("⏸", e, "→ run the same command again to resume")


if __name__ == "__main__":
    main()
