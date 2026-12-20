"""Latency (batch size 1), GFLOPs and parameters of every trained model, measured in one session on one GPU.

Usage
-----
    python scripts/benchmark_speed.py --data data/phlebotomes_v1 --out runs --seed 2

Faster R-CNN: best.pt of <exp>_s<seed>; latency includes the internal resize/normalisation and NMS.
YOLOv8: best.pt of <model>_train; latency includes pre-processing, inference and NMS (images pre-loaded).
GFLOPs for an 800 x 800 input (convolutions and matrix products, 1 MAC = 2 FLOPs).
Writes <out>/speed.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import sandfly_frcnn as S  # noqa: E402
from train_frcnn import build, ABLATION  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    te = S.YoloDetectionDataset(a.data, "test")
    sp = {"_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    for name in ABLATION:
        w = os.path.join(a.out, f"{name}_s{a.seed}", "best.pt")
        if not os.path.exists(w):
            continue
        m = build(name, verbose=False).to(device).eval(); m.load_state_dict(torch.load(w, map_location=device))
        r = S.measure_speed(m, te, device, n=a.n, warmup=10); r.update(S.count_params(m))
        r["gflops_800"] = S.measure_flops(m, device, 800); sp[name] = r
        print(name, {k: round(v, 2) for k, v in r.items()})
    try:
        import cv2
        from ultralytics import YOLO
        from ultralytics.utils.torch_utils import get_flops
    except ImportError:
        YOLO = None
    for tag in ["yolov8s", "yolov8m"]:
        w = os.path.join(a.out, f"{tag}_train", "weights", "best.pt")
        if YOLO is None or not os.path.exists(w):
            continue
        y = YOLO(w); imgs = [cv2.imread(os.path.join(te.img_dir, f)) for f in te.files[:a.n + 10]]
        for im in imgs[:10]: y.predict(im, imgsz=800, verbose=False)
        ts = []
        for im in imgs[10:]:
            sync(); t0 = time.perf_counter(); y.predict(im, imgsz=800, verbose=False); sync(); ts.append(time.perf_counter() - t0)
        ms = 1000 * float(np.mean(ts))
        sp[tag] = dict(latency_ms=ms, fps=1000 / ms, params_M=sum(p.numel() for p in y.model.parameters()) / 1e6,
                       gflops_800=float(get_flops(y.model, imgsz=800)))
        print(tag, {k: round(v, 2) for k, v in sp[tag].items()})
    json.dump(sp, open(os.path.join(a.out, "speed.json"), "w"), indent=2)
    print("Saved", os.path.join(a.out, "speed.json"))


if __name__ == "__main__":
    main()
