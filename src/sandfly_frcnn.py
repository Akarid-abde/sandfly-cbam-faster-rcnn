# ============================================================================
# sandfly_frcnn.py - Faster R-CNN (ResNet-50-FPN) with stage-level gated CBAM,
# focal loss and loss-driven adaptive class weighting for the detection of
# phlebotomine sandfly anatomical structures.
#
# Design choices (see the article, Section 3):
#   - Focal loss and adaptive class weighting replace the cross-entropy of the
#     RoI classification head (hook on torchvision's fastrcnn_loss).
#   - Adaptive class weighting: EMA of the per-class loss, no gradient,
#     weights clipped to [w_min, w_max] and renormalised to mean 1.
#   - FrozenBatchNorm2d in the backbone, as in torchvision detection models.
#   - All variants start from the same COCO-pretrained Faster R-CNN weights;
#     CBAM parameters are the only new parameters.
#   - CBAM is attached through a zero-initialised residual gate
#     (cbam_mode="gated"), so every variant equals the baseline at step 0.
#   - Same RPN/RoI hyper-parameters for every variant (torchvision defaults).
# ============================================================================

import math, os, random, time, json
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models.detection import FasterRCNN, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection import roi_heads as _rh
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.ops import FrozenBatchNorm2d, box_iou
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool


# ════════════════════════════════════════════════════════════════════════════
# 1. CBAM
# ════════════════════════════════════════════════════════════════════════════
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False), nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False))

    def forward(self, x):
        a = self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3)))
        return x * torch.sigmoid(a)[:, :, None, None]


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.store = False      # set True to keep the last map (qualitative figures)
        self.last_map = None

    def forward(self, x):
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], 1)
        a = torch.sigmoid(self.conv(s))
        if self.store:
            self.last_map = a.detach().cpu()
        return x * a


class CBAM(nn.Module):
    """Woo et al. (ECCV 2018): channel attention followed by spatial attention.

    mode="plain" : y = SA(CA(x))                       (as in the original code)
    mode="gated" : y = x + g * (SA(CA(x)) - x),  g=0 at init (learnable scalar)
                   -> identity at initialisation, preserves pretrained features.
    """
    def __init__(self, channels, reduction=16, spatial_kernel=7, mode="gated"):
        super().__init__()
        assert mode in ("plain", "gated")
        self.mode = mode
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(spatial_kernel)
        if mode == "gated":
            self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        y = self.sa(self.ca(x))
        if self.mode == "gated":
            return x + self.gate * (y - x)
        return y


# ════════════════════════════════════════════════════════════════════════════
# 2. ResNet-50 body (+ optional stage-level CBAM) + FPN
#    Attribute names mirror torchvision so COCO weights load directly.
# ════════════════════════════════════════════════════════════════════════════
class ResNet50Body(nn.Module):
    def __init__(self, imagenet=True, cbam_mode="gated", reduction=16):
        super().__init__()
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if imagenet else None,
                     norm_layer=FrozenBatchNorm2d)
        self.conv1, self.bn1, self.relu, self.maxpool = r.conv1, r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        chans = [256, 512, 1024, 2048]
        if cbam_mode in (None, "none"):
            self.cbam1 = self.cbam2 = self.cbam3 = self.cbam4 = None
        else:
            self.cbam1, self.cbam2, self.cbam3, self.cbam4 = [
                CBAM(c, reduction, 7, cbam_mode) for c in chans]

    @staticmethod
    def _a(m, x):
        return x if m is None else m(x)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self._a(self.cbam1, self.layer1(x))
        c3 = self._a(self.cbam2, self.layer2(c2))
        c4 = self._a(self.cbam3, self.layer3(c3))
        c5 = self._a(self.cbam4, self.layer4(c4))
        return OrderedDict([("0", c2), ("1", c3), ("2", c4), ("3", c5)])


class BackboneWithFPN(nn.Module):
    def __init__(self, body, out_channels=256):
        super().__init__()
        self.body = body
        self.fpn = FeaturePyramidNetwork([256, 512, 1024, 2048], out_channels,
                                         extra_blocks=LastLevelMaxPool())
        self.out_channels = out_channels

    def forward(self, x):
        return self.fpn(self.body(x))


def _freeze(body, trainable_layers):
    """Same convention as torchvision: train the last `trainable_layers` stages."""
    assert 0 <= trainable_layers <= 5
    train = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable_layers]
    if trainable_layers == 5:
        train.append("bn1")
    for name, p in body.named_parameters():
        if name.startswith("cbam"):
            p.requires_grad_(True)          # attention modules always trained
        else:
            p.requires_grad_(any(name.startswith(t) for t in train))


# ════════════════════════════════════════════════════════════════════════════
# 3. ROI classification loss: CE | Focal, with optional adaptive class weights
# ════════════════════════════════════════════════════════════════════════════
class DetectionClsLoss(nn.Module):
    """Per-RoI classification loss used inside the Fast R-CNN head.

    loss_i = w_{y_i} * (1 - p_t,i)^gamma * CE_i          (gamma=0 -> plain CE)

    Adaptive weights (foreground classes c=1..C, background weight fixed to 1):
        L̄_c(t) = m * L̄_c(t-1) + (1-m) * mean_{i: y_i=c} loss_i     (EMA, no grad)
        w_c     = clip( (L̄_c / mean_k L̄_k)^beta , w_min, w_max ),  renormalised to mean 1
    Classes with a higher running loss receive a proportionally larger weight.
    """
    def __init__(self, num_classes, focal=False, gamma=2.0, adaptive=False,
                 momentum=0.9, beta=1.0, w_min=0.5, w_max=3.0, warmup_iters=200):
        super().__init__()
        self.nc, self.focal, self.gamma = num_classes, focal, gamma
        self.adaptive, self.m, self.beta = adaptive, momentum, beta
        self.w_min, self.w_max, self.warmup = w_min, w_max, warmup_iters
        self.register_buffer("ema", torch.zeros(num_classes))
        self.register_buffer("seen", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("weights", torch.ones(num_classes))
        self.register_buffer("it", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def _update(self, per_sample, labels):
        sums = torch.zeros(self.nc, device=labels.device).index_add_(0, labels, per_sample)
        cnts = torch.zeros(self.nc, device=labels.device).index_add_(
            0, labels, torch.ones_like(per_sample))
        present = cnts > 0
        mean = sums / cnts.clamp(min=1)
        first = present & ~self.seen
        upd = present & self.seen
        self.ema[first] = mean[first]
        self.ema[upd] = self.m * self.ema[upd] + (1 - self.m) * mean[upd]
        self.seen |= present
        self.it += 1
        fg = torch.arange(self.nc, device=labels.device) > 0
        valid = fg & self.seen
        w = torch.ones(self.nc, device=labels.device)
        if self.it.item() > self.warmup and valid.any():
            ratio = self.ema[valid] / self.ema[valid].mean().clamp(min=1e-8)
            wv = ratio.pow(self.beta).clamp(self.w_min, self.w_max)
            w[valid] = wv / wv.mean()
        self.weights.copy_(w)

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits.float(), labels, reduction="none")
        loss = ce
        if self.focal:
            p_t = torch.exp(-ce)
            loss = (1.0 - p_t).pow(self.gamma) * ce
        if self.adaptive:
            if self.training:
                self._update(loss.detach(), labels)
            loss = loss * self.weights[labels]
        return loss.mean()


_ACTIVE_CRIT = [None]
_ORIG_FASTRCNN_LOSS = _rh.fastrcnn_loss


def _fastrcnn_loss_custom(class_logits, box_regression, labels, regression_targets):
    crit = _ACTIVE_CRIT[0]
    if crit is None:
        return _ORIG_FASTRCNN_LOSS(class_logits, box_regression, labels, regression_targets)
    labels = torch.cat(labels, dim=0)
    regression_targets = torch.cat(regression_targets, dim=0)
    cls_loss = crit(class_logits, labels)
    pos = torch.where(labels > 0)[0]
    labels_pos = labels[pos]
    N = class_logits.shape[0]
    box_regression = box_regression.reshape(N, box_regression.size(-1) // 4, 4)
    box_loss = F.smooth_l1_loss(box_regression[pos, labels_pos], regression_targets[pos],
                                beta=1 / 9, reduction="sum") / labels.numel()
    return cls_loss, box_loss


_rh.fastrcnn_loss = _fastrcnn_loss_custom   # module-level hook (falls back to original)


class RoIHeadsCustomLoss(RoIHeads):
    """RoIHeads whose classification loss is `self.cls_criterion`."""
    def forward(self, features, proposals, image_shapes, targets=None):
        _ACTIVE_CRIT[0] = getattr(self, "cls_criterion", None)
        try:
            return super().forward(features, proposals, image_shapes, targets)
        finally:
            _ACTIVE_CRIT[0] = None


# ════════════════════════════════════════════════════════════════════════════
# 4. Model builder (single entry point for every ablation variant)
# ════════════════════════════════════════════════════════════════════════════
def build_model(num_classes, cbam_mode="gated", focal=False, adaptive=False,
                gamma=2.0, coco_init=True, trainable_layers=3,
                min_size=800, max_size=1333, adaptive_kwargs=None, verbose=True):
    """num_classes: object classes WITHOUT background (7 for Phlebotome v3)."""
    nc = num_classes + 1
    body = ResNet50Body(imagenet=not coco_init, cbam_mode=cbam_mode)
    backbone = BackboneWithFPN(body)
    model = FasterRCNN(backbone, num_classes=91 if coco_init else nc,
                       min_size=min_size, max_size=max_size)
    if coco_init:
        sd = FasterRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        non_cbam_missing = [k for k in missing if ".cbam" not in k]
        assert not non_cbam_missing and not unexpected, (non_cbam_missing, unexpected)
        in_feat = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, nc)
    _freeze(body, trainable_layers)

    model.roi_heads.__class__ = RoIHeadsCustomLoss
    model.roi_heads.cls_criterion = DetectionClsLoss(
        nc, focal=focal, gamma=gamma, adaptive=adaptive, **(adaptive_kwargs or {}))

    if verbose:
        tot = sum(p.numel() for p in model.parameters())
        trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
        cb = sum(p.numel() for n, p in model.named_parameters() if ".cbam" in n)
        print(f"[build_model] cbam={cbam_mode} focal={focal} adaptive={adaptive} "
              f"| params {tot/1e6:.2f}M (trainable {trn/1e6:.2f}M, CBAM {cb/1e3:.1f}K)")
    return model


# Ablation grid (E1–E8). E1–E5 = minimum design; E6–E8 complete the 2^3 factorial.
EXPERIMENTS = OrderedDict([
    ("E1_baseline",          dict(cbam_mode="none",  focal=False, adaptive=False)),
    ("E2_cbam",              dict(cbam_mode="gated", focal=False, adaptive=False)),
    ("E3_focal",             dict(cbam_mode="none",  focal=True,  adaptive=False)),
    ("E4_adaptive",          dict(cbam_mode="none",  focal=False, adaptive=True)),
    ("E5_full",              dict(cbam_mode="gated", focal=True,  adaptive=True)),
    ("E6_cbam_focal",        dict(cbam_mode="gated", focal=True,  adaptive=False)),
    ("E7_focal_adaptive",    dict(cbam_mode="none",  focal=True,  adaptive=True)),
    ("E8_cbam_adaptive",     dict(cbam_mode="gated", focal=False, adaptive=True)),
    ("X1_cbam_plain",        dict(cbam_mode="plain", focal=False, adaptive=False)),  # original insertion
])


# ════════════════════════════════════════════════════════════════════════════
# 5. Dataset (YOLO / Roboflow export: <split>/images, <split>/labels, data.yaml)
# ════════════════════════════════════════════════════════════════════════════
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


class YoloDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, root, split="train", train=False, hflip_p=0.5):
        from PIL import Image  # noqa
        self.img_dir = os.path.join(root, split, "images")
        self.lbl_dir = os.path.join(root, split, "labels")
        self.files = sorted(f for f in os.listdir(self.img_dir) if f.lower().endswith(IMG_EXT))
        self.train, self.hflip_p = train, hflip_p

    def __len__(self):
        return len(self.files)

    def _read_labels(self, stem, W, H):
        boxes, labels = [], []
        p = os.path.join(self.lbl_dir, stem + ".txt")
        if os.path.exists(p):
            for line in open(p):
                v = line.split()
                if len(v) < 5:
                    continue
                c, xc, yc, w, h = int(v[0]), *map(float, v[1:5])
                if len(v) > 5:  # polygon (segmentation export) -> bbox
                    pts = np.array(list(map(float, v[1:])), dtype=np.float32).reshape(-1, 2)
                    x1, y1 = pts.min(0); x2, y2 = pts.max(0)
                else:
                    x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
                x1, x2 = np.clip([x1 * W, x2 * W], 0, W)
                y1, y2 = np.clip([y1 * H, y2 * H], 0, H)
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    boxes.append([x1, y1, x2, y2]); labels.append(c + 1)  # 0 = background
        return boxes, labels

    def __getitem__(self, i):
        from PIL import Image
        f = self.files[i]
        img = Image.open(os.path.join(self.img_dir, f)).convert("RGB")
        W, H = img.size
        boxes, labels = self._read_labels(os.path.splitext(f)[0], W, H)
        img = torchvision.transforms.functional.to_tensor(img)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)
        if self.train and random.random() < self.hflip_p:
            img = img.flip(-1)
            boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
        return img, {"boxes": boxes, "labels": labels, "image_id": torch.tensor(i)}


def collate(batch):
    return tuple(zip(*batch))


def dataset_statistics(root, class_names, splits=("train", "valid", "test")):
    """Instances per class/split and relative box area -> Table 1 / Fig. dataset."""
    out = {}
    for s in splits:
        if not os.path.isdir(os.path.join(root, s)):
            continue
        ds = YoloDetectionDataset(root, s)
        cnt = np.zeros(len(class_names), int); areas = [[] for _ in class_names]
        for i in range(len(ds)):
            from PIL import Image
            W, H = Image.open(os.path.join(ds.img_dir, ds.files[i])).size
            b, l = ds._read_labels(os.path.splitext(ds.files[i])[0], W, H)
            for bb, ll in zip(b, l):
                cnt[ll - 1] += 1
                areas[ll - 1].append((bb[2] - bb[0]) * (bb[3] - bb[1]) / (W * H))
        out[s] = {"images": len(ds),
                  "instances": dict(zip(class_names, cnt.tolist())),
                  "median_rel_area": {c: (float(np.median(a)) if a else None)
                                      for c, a in zip(class_names, areas)}}
    return out


# ════════════════════════════════════════════════════════════════════════════
# 6. Training
# ════════════════════════════════════════════════════════════════════════════
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model, lr=0.01, momentum=0.9, weight_decay=1e-4):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    # sanity check: every CBAM parameter is optimised
    ids = {id(p) for p in params}
    assert all(id(p) in ids for n, p in model.named_parameters() if ".cbam" in n)
    return opt


def make_scheduler(opt, total_iters, warmup_iters=500, min_ratio=0.01):
    def f(it):
        if it < warmup_iters:
            return 0.001 + (1 - 0.001) * it / warmup_iters
        p = (it - warmup_iters) / max(1, total_iters - warmup_iters)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def train_one_epoch(model, loader, opt, sched, device, scaler=None, use_amp=True,
                    clip_grad=10.0, log_every=50):
    model.train()
    agg, n = {}, 0
    for it, (images, targets) in enumerate(loader):
        images = [im.to(device, non_blocking=True) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
        if not torch.isfinite(loss):
            print("non-finite loss, skipping batch", {k: v.item() for k, v in loss_dict.items()})
            opt.zero_grad(set_to_none=True); continue
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], clip_grad)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], clip_grad)
            opt.step()
        sched.step()
        for k, v in loss_dict.items():
            agg[k] = agg.get(k, 0.0) + v.item()
        agg["loss"] = agg.get("loss", 0.0) + loss.item(); n += 1
        if log_every and it % log_every == 0:
            print(f"  it {it:5d}/{len(loader)}  loss {loss.item():.4f}  lr {opt.param_groups[0]['lr']:.5f}")
    out = {k: v / max(n, 1) for k, v in agg.items()}
    crit = model.roi_heads.cls_criterion
    out["class_weights"] = crit.weights.detach().cpu().tolist()
    out["cbam_gates"] = [float(m.gate) for m in model.modules()
                         if isinstance(m, CBAM) and m.mode == "gated"]
    return out


# ════════════════════════════════════════════════════════════════════════════
# 7. Evaluation: COCO mAP (torchmetrics), per-class AP, P/R/F1, speed, FLOPs
# ════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, gts = [], []
    for images, targets in loader:
        out = model([im.to(device) for im in images])
        preds += [{k: v.cpu() for k, v in o.items()} for o in out]
        gts += [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
    return preds, gts


def prf_at(preds, gts, num_classes, score_thr=0.5, iou_thr=0.5):
    """Greedy one-to-one matching per image and class. Classes are 1..num_classes."""
    tp = np.zeros(num_classes + 1); fp = np.zeros(num_classes + 1); fn = np.zeros(num_classes + 1)
    for p, g in zip(preds, gts):
        keep = p["scores"] >= score_thr
        pb, pl, ps = p["boxes"][keep], p["labels"][keep], p["scores"][keep]
        for c in range(1, num_classes + 1):
            pc, gc = pb[pl == c], g["boxes"][g["labels"] == c]
            order = ps[pl == c].argsort(descending=True); pc = pc[order]
            if len(gc) == 0:
                fp[c] += len(pc); continue
            if len(pc) == 0:
                fn[c] += len(gc); continue
            iou = box_iou(pc, gc); used = torch.zeros(len(gc), dtype=torch.bool)
            for i in range(len(pc)):
                v, j = (iou[i] * (~used)).max(0)
                if v >= iou_thr:
                    used[j] = True; tp[c] += 1
                else:
                    fp[c] += 1
            fn[c] += (~used).sum().item()
    P = tp / np.maximum(tp + fp, 1); R = tp / np.maximum(tp + fn, 1)
    F1 = 2 * P * R / np.maximum(P + R, 1e-9)
    s = slice(1, None)
    micro_p = tp[s].sum() / max(tp[s].sum() + fp[s].sum(), 1)
    micro_r = tp[s].sum() / max(tp[s].sum() + fn[s].sum(), 1)
    return {"precision": P[s].tolist(), "recall": R[s].tolist(), "f1": F1[s].tolist(),
            "macro_P": float(P[s].mean()), "macro_R": float(R[s].mean()), "macro_F1": float(F1[s].mean()),
            "micro_P": float(micro_p), "micro_R": float(micro_r),
            "micro_F1": float(2 * micro_p * micro_r / max(micro_p + micro_r, 1e-9))}


def coco_map(preds, gts, num_classes):
    from torchmetrics.detection import MeanAveragePrecision
    m = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    m.update(preds, gts)
    r = m.compute()
    nan = lambda v: float("nan") if float(v) < 0 else float(v)   # -1 = class absent from GT
    per_cls = {int(c): nan(a) for c, a in zip(r["classes"], r["map_per_class"])}
    # per-class AP50
    ap50 = {}
    for c in range(1, num_classes + 1):
        mc = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5])
        mc.update([{k: v[p["labels"] == c] for k, v in p.items()} for p in preds],
                  [{k: v[g["labels"] == c] for k, v in g.items()} for g in gts])
        ap50[c] = nan(mc.compute()["map"])
    return {"mAP50_95": float(r["map"]), "mAP50": float(r["map_50"]), "mAP75": float(r["map_75"]),
            "mAP_small": float(r["map_small"]), "mAP_medium": float(r["map_medium"]),
            "mAP_large": float(r["map_large"]), "AP50_95_per_class": per_cls, "AP50_per_class": ap50}


def evaluate(model, loader, device, num_classes):
    preds, gts = predict(model, loader, device)
    res = coco_map(preds, gts, num_classes)
    res.update(prf_at(preds, gts, num_classes))
    return res, preds, gts


@torch.no_grad()
def measure_speed(model, dataset, device, n=100, warmup=10):
    model.eval(); ts = []
    warmup = min(warmup, len(dataset) // 2)
    for i in range(min(n + warmup, len(dataset))):
        img = dataset[i][0].to(device)
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); model([img])
        if device.type == "cuda": torch.cuda.synchronize()
        if i >= warmup: ts.append(time.perf_counter() - t0)
    ms = 1000 * float(np.mean(ts)) if ts else float("nan")
    return {"latency_ms": ms, "fps": 1000 / ms if ts else float("nan")}


@torch.no_grad()
def measure_flops(model, device, size=800):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval(); x = [torch.rand(3, size, size, device=device)]
        with FlopCounterMode(display=False) as fc:
            model(x)
        return fc.get_total_flops() / 1e9   # GFLOPs (1 MAC = 2 FLOPs) at size x size input
    except Exception as e:
        print("FLOP counting failed:", e); return float("nan")


def count_params(model):
    return {"params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "cbam_params_K": sum(p.numel() for n, p in model.named_parameters() if ".cbam" in n) / 1e3}
