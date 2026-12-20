"""Train YOLOv8 references and evaluate them with the same evaluator as Faster R-CNN.

Usage
-----
    python scripts/train_yolo.py --data data/phlebotomes_v1 --out runs --models yolov8s yolov8m

Default Ultralytics recipe, 100 epochs, 800 px, batch 8, seed 0 (as in the article).
An interrupted training resumes from <out>/<model>_train/weights/last.pt.
Test predictions (conf 0.001, IoU 0.6, max 100 detections) are re-scored with
sandfly_frcnn.coco_map / prf_at and saved to <out>/<model>_s0/final.json and test_preds.pt.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import sandfly_frcnn as S  # noqa: E402

YOLO_CFG = dict(epochs=100, imgsz=800, batch=8, seed=0)


class TimeUp(Exception):
    pass


def train(tag, args, t_start):
    from ultralytics import YOLO
    tdir = os.path.join(args.out, f"{tag}_train"); last = os.path.join(tdir, "weights", "last.pt")
    if os.path.exists(os.path.join(tdir, "weights", "best.pt")) and not os.path.exists(last):
        print("✓ training already done:", tag); return

    def guard(trainer):        # called after last.pt is saved: stop cleanly if the next epoch does not fit
        if not args.time_budget_h or trainer.epoch + 1 >= trainer.epochs:
            return
        left_h = args.time_budget_h - (time.time() - t_start) / 3600
        if (getattr(trainer, "epoch_time", None) or 600) * 1.2 / 3600 + 5 / 60 > left_h:
            raise TimeUp(f"{tag}: stopping after epoch {trainer.epoch + 1}")

    if os.path.exists(last):
        model = YOLO(last); model.add_callback("on_fit_epoch_end", guard); model.train(resume=True)
    else:
        model = YOLO(f"{tag}.pt"); model.add_callback("on_fit_epoch_end", guard)
        model.train(data=os.path.join(os.path.abspath(args.data), "data.yaml"), project=os.path.abspath(args.out),
                    name=f"{tag}_train", exist_ok=True, workers=2, plots=False, **YOLO_CFG)
    if os.path.exists(last):
        os.remove(last)


def evaluate(tag, args):
    from ultralytics import YOLO
    rdir = os.path.join(args.out, f"{tag}_s0")
    if os.path.exists(os.path.join(rdir, "final.json")):
        print("✓ evaluation already done:", tag); return
    te = S.YoloDetectionDataset(args.data, "test")
    best = YOLO(os.path.join(args.out, f"{tag}_train", "weights", "best.pt"))
    preds, gts = [], []
    for i in range(len(te)):
        _, t = te[i]
        r = best.predict(os.path.join(te.img_dir, te.files[i]), conf=0.001, iou=0.6, imgsz=YOLO_CFG["imgsz"],
                         max_det=100, verbose=False)[0]
        preds.append(dict(boxes=r.boxes.xyxy.cpu().float(), scores=r.boxes.conf.cpu().float(),
                          labels=r.boxes.cls.cpu().long() + 1))       # 0 = background in the evaluator
        gts.append(dict(boxes=t["boxes"], labels=t["labels"]))
    res = S.coco_map(preds, gts, 7); res.update(S.prf_at(preds, gts, 7))
    res.update(name=tag, seed=YOLO_CFG["seed"], params_M=sum(p.numel() for p in best.model.parameters()) / 1e6)
    os.makedirs(rdir, exist_ok=True)
    torch.save(dict(preds=preds, gts=gts), os.path.join(rdir, "test_preds.pt"))
    json.dump(res, open(os.path.join(rdir, "final.json"), "w"), indent=2)
    print(f"■ {tag}: test mAP50 {res['mAP50']:.4f} | mAP50:95 {res['mAP50_95']:.4f} | mAP75 {res['mAP75']:.4f} | F1 {res['macro_F1']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--models", nargs="+", default=["yolov8s", "yolov8m"])
    ap.add_argument("--time-budget-h", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="Override (tests only)")
    ap.add_argument("--imgsz", type=int, default=None, help="Override (tests only)")
    args = ap.parse_args()
    if args.epochs: YOLO_CFG["epochs"] = args.epochs
    if args.imgsz: YOLO_CFG["imgsz"] = args.imgsz
    t_start = time.time()
    try:
        for tag in args.models:
            train(tag, args, t_start); evaluate(tag, args)
        print("✅ all requested YOLO models are finished")
    except TimeUp as e:
        print("⏸", e, "→ run the same command again to resume")


if __name__ == "__main__":
    main()
