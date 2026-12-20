"""Download the Phlebotomes dataset from Kaggle and prepare it for training.

Usage
-----
    python scripts/prepare_data.py --version 1 --out data/phlebotomes_v1          # partition used in the article
    python scripts/prepare_data.py --version 5 --split clean --out data/clean     # leakage-free partition

The script
  1. downloads the chosen version of https://www.kaggle.com/datasets/abderrahimakarid/phlebotomes
     with kagglehub (a Kaggle account and API token are required outside Kaggle notebooks),
  2. finds the YOLO folder (train/valid/test with images/ and labels/),
  3. copies it to --out, renames the classes to English without changing their indices,
  4. writes a data.yaml with absolute paths (usable by Ultralytics),
  5. prints the number of images per subset and checks it when --expect is given.
"""
import argparse
import glob
import json
import os
import shutil

import yaml

NEW_NAMES = ["Wings", "Cibarium", "GMale", "Gfemele", "Head", "Pharynx", "Sandfly"]
ORIGINAL_NAMES = ["Ailes", "Cibarium", "GMale", "Gfemelle", "Head", "Pharynx", "Sandflay"]
# Image counts of the partitions (train, valid, test)
EXPECTED = {"v1": (3682, 364, 178), "clean": (2856, 273, 139)}


def find_yolo_root(base, split):
    """Return the folder that contains data.yaml and train/valid/test for the requested split."""
    cands = []
    for y in glob.glob(os.path.join(base, "**", "data.yaml"), recursive=True):
        root = os.path.dirname(y)
        if all(os.path.isdir(os.path.join(root, s, "images")) for s in ("train", "test")):
            cands.append(root)
    if split == "clean":
        cands = [c for c in cands if "clean" in c.lower()]
    elif split == "v1":
        cands = [c for c in cands if "clean" not in c.lower()]
    if not cands:
        raise SystemExit(f"No YOLO folder for split '{split}' found under {base}")
    return sorted(cands, key=len)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1, help="Kaggle dataset version (1 = article, 5 = with clean split)")
    ap.add_argument("--split", choices=["v1", "clean"], default="v1")
    ap.add_argument("--source", default=None, help="Use an already downloaded/extracted folder instead of kagglehub")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", action="store_true", help="Fail if the image counts differ from those of the article")
    a = ap.parse_args()

    if a.source:
        base = a.source
    else:
        import kagglehub
        base = kagglehub.dataset_download(f"abderrahimakarid/phlebotomes/versions/{a.version}")
    root = find_yolo_root(base, a.split)
    print("Source:", root)

    shutil.rmtree(a.out, ignore_errors=True)
    shutil.copytree(root, a.out)
    if not os.path.isdir(os.path.join(a.out, "valid")) and os.path.isdir(os.path.join(a.out, "val")):
        os.rename(os.path.join(a.out, "val"), os.path.join(a.out, "valid"))

    cfg = yaml.safe_load(open(os.path.join(a.out, "data.yaml")))
    old = list(cfg["names"].values()) if isinstance(cfg["names"], dict) else list(cfg["names"])
    if old not in (ORIGINAL_NAMES, NEW_NAMES):
        raise SystemExit(f"Unexpected class order: {old}")
    out = os.path.abspath(a.out)
    cfg.update(path=out, train="train/images", val="valid/images", test="test/images", names=NEW_NAMES, nc=7)
    yaml.safe_dump(cfg, open(os.path.join(out, "data.yaml"), "w"), sort_keys=False)

    counts = tuple(len(os.listdir(os.path.join(out, s, "images"))) for s in ("train", "valid", "test"))
    print("Images (train, valid, test):", counts)
    if a.expect and counts != EXPECTED[a.split]:
        raise SystemExit(f"Counts {counts} differ from the expected {EXPECTED[a.split]}")
    json.dump({"source": root, "split": a.split, "version": a.version, "counts": counts},
              open(os.path.join(out, "prepare_info.json"), "w"), indent=2)
    print("Ready:", out)


if __name__ == "__main__":
    main()
