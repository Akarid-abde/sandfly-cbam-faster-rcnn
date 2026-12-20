# Attention and adaptive loss weighting in Faster R-CNN for fine-grained phlebotomine sandfly detection

Code, configuration and results of the article:

> A. Akarid, S. Ait El Asri, S. El Adib, and N. Raissouni, "Attention and adaptive loss weighting in Faster R-CNN for fine-grained phlebotomine sandfly detection: a controlled ablation study," *IAES International Journal of Artificial Intelligence (IJ-AI)*, submitted.

The study detects seven anatomical structures of phlebotomine sandflies (wings, cibarium, male genitalia, female genitalia, head, pharynx, whole specimen) and measures, in a controlled ablation, the effect of three extensions of a COCO-pretrained Faster R-CNN (ResNet-50-FPN):

| ID | CBAM (gated, C2–C5) | Focal loss (RoI head) | Adaptive class weighting |
|---|---|---|---|
| E1 | – | – | – |
| E2 | ✓ | – | – |
| E3 | – | ✓ | – |
| E4 | – | – | ✓ |
| E5 | ✓ | ✓ | ✓ |

Every variant shares the initialisation, data split, schedule and evaluator, and is trained with seeds 0, 1 and 2. YOLOv8s and YOLOv8m are trained once as external references and re-scored with the same evaluator.

## Repository

```
src/sandfly_frcnn.py         model (gated CBAM, focal loss, adaptive weighting), dataset, training, evaluation
scripts/prepare_data.py      download the Kaggle dataset, rename classes, write data.yaml
scripts/train_frcnn.py       ablation E1–E5 for one or several seeds (resumable, optional time budget)
scripts/train_yolo.py        YOLOv8s/m references, re-scored with the same evaluator (resumable)
scripts/benchmark_speed.py   latency (batch 1), GFLOPs and parameters of all models on one GPU
scripts/summarize.py         per-run table, mean ± std over seeds, per-class AP, paired bootstrap
notebooks/reproduce_colab_kaggle.ipynb   the whole protocol on Google Colab or Kaggle
results/                     results of the article (per-run final.json, history.json, test_preds.pt, tables)
```

## Data

Dataset: **Phlebotomes**, Kaggle — https://www.kaggle.com/datasets/abderrahimakarid/phlebotomes

* **Version 1** (used in the article): 4 224 images, 3 682 / 364 / 178 (train / valid / test), 6 377 boxes, YOLO format.
  The partition was made file by file after augmentation; an audit (Akarid *et al.*, *PLoS Negl. Trop. Dis.*, under revision) found that
  123 of the 178 test images and 282 of the 364 validation images have a copy (identical, flipped, rotated or re-framed) in another subset.
  **Absolute scores on this partition are optimistic.**
* **Version 5** adds `sandfly_clean_split/`, a leakage-free group-aware partition (952 / 273 / 139 distinct pictures).
  Use `--split clean` to repeat the experiments on it.

Classes (indices unchanged, labels renamed): `0 Wings (Ailes)`, `1 Cibarium`, `2 GMale`, `3 Gfemele (Gfemelle)`, `4 Head`, `5 Pharynx`, `6 Sandfly (Sandflay)`.

## Installation

```bash
git clone https://github.com/Akarid-abde/sandfly-cbam-faster-rcnn
cd sandfly-cbam-faster-rcnn
pip install -r requirements.txt
```

Tested with Python 3.12–3.13, PyTorch 2.11–2.14, torchvision 0.26–0.29, Ultralytics 8.4, on NVIDIA T4 GPUs (Google Colab and Kaggle).

## Reproducing the article

```bash
# 1. data (a Kaggle API token is required outside Kaggle)
python scripts/prepare_data.py --version 1 --split v1 --out data/phlebotomes_v1 --expect

# 2. Faster R-CNN ablation, three seeds (≈ 2.6–3.3 h per run on a T4)
python scripts/train_frcnn.py --data data/phlebotomes_v1 --out runs --exp all --seeds 0 1 2

# 3. YOLOv8 references
python scripts/train_yolo.py --data data/phlebotomes_v1 --out runs --models yolov8s yolov8m

# 4. speed and tables
python scripts/benchmark_speed.py --data data/phlebotomes_v1 --out runs --seed 2
python scripts/summarize.py --runs runs --out results --bootstrap 300
```

On Kaggle, add `--time-budget-h 4.5` to stop cleanly before the session limit, save the version, add its output as input of the next session and run the same command again. The notebook `notebooks/reproduce_colab_kaggle.ipynb` does all of this.

### Training configuration (all Faster R-CNN variants)

| Setting | Value |
|---|---|
| Initialisation | COCO-pretrained Faster R-CNN R50-FPN (torchvision); CBAM gates initialised to 0 |
| Trainable stages | conv layers of C3–C5 (`trainable_layers=3`), FrozenBatchNorm |
| Input size | shorter side 800 px, longer side ≤ 1 333 px |
| Optimiser | SGD, momentum 0.9, weight decay 1e-4, batch 4 |
| Learning rate | 0.005, linear warm-up 500 iterations, cosine decay to 1% |
| Epochs | 24, validation every 2 epochs, best checkpoint by validation mAP@50:95 |
| Augmentation | horizontal flip (p = 0.5) |
| Focal loss | γ = 2 |
| Adaptive weighting | EMA momentum 0.9, β = 1, weights in [0.5, 3], warm-up 200 iterations |
| Precision | mixed precision (AMP), gradient clipping at 10 |
| Seeds | 0, 1, 2 |

YOLOv8: default Ultralytics recipe, 100 epochs, 800 px, batch 8, seed 0.

## Results (test set of version 1, %)

Mean ± standard deviation over seeds 0, 1 and 2 (`results/summary.csv`):

| Model | mAP@50 | mAP@50:95 | mAP@75 | F1 |
|---|---|---|---|---|
| E1 baseline | 93.10 ± 0.53 | 71.77 ± 1.08 | 80.62 ± 2.28 | 92.29 ± 0.50 |
| E2 CBAM | 92.64 ± 0.60 | 70.74 ± 0.09 | 79.51 ± 0.18 | 92.94 ± 0.30 |
| E3 focal loss | **94.61 ± 0.39** | **71.89 ± 0.14** | 79.01 ± 0.95 | 92.25 ± 0.70 |
| E4 adaptive weighting | 93.66 ± 0.41 | 71.53 ± 0.31 | 80.11 ± 1.15 | 92.72 ± 0.19 |
| E5 full | 94.42 ± 0.44 | 71.61 ± 0.15 | 79.31 ± 0.58 | 92.64 ± 0.29 |

| Model (one run) | mAP@50 | mAP@50:95 | mAP@75 | F1 | Params (M) | GFLOPs (800 px) | Latency T4 (ms) |
|---|---|---|---|---|---|---|---|
| YOLOv8s | 98.21 | 78.35 | 85.42 | 96.76 | 11.1 | 44.8 | 26.7 |
| YOLOv8m | 98.52 | 81.08 | 88.92 | 96.55 | 25.9 | 123.6 | 65.5 |
| Faster R-CNN E1 | – | – | – | – | 41.3 | 267.9 | 122.8 |
| Faster R-CNN E5 | – | – | – | – | 42.0 | 267.9 | 126.8 |

Main findings: the focal loss raises mAP@50 in every seed; no extension changes mAP@50:95 beyond the seed-to-seed variation of the baseline; the CBAM gates converge to the same negative values in every run; YOLOv8 trained with its default recipe is far more accurate and faster. Paired bootstrap intervals per seed are in `results/bootstrap.json`. The YOLOv8m per-class predictions are not included in `results/runs/`.

## Citation

If you use this code, please cite the article above and the dataset:

> A. Akarid, "Phlebotomes," Kaggle. https://www.kaggle.com/datasets/abderrahimakarid/phlebotomes

## Licence

Code: MIT (see `LICENSE`). Data: see the licence of the Kaggle record.
