"""Step 09. Train the live detector (D-002, D-012): SSDLite on MobileNetV4-Conv-Medium, one class per genus.

Boxes come from manifests/boxes.parquet (data/pseudo_boxes, OWLv2), cleaned at load with
pseudo_boxes.drop_nested(). Each image keeps BioCLIP's observation-grouped split, so detector
train/val/test never share an observation. Train on train, pick the epoch on val genus AP50, and
report test once with the chosen checkpoint. Detection classes are the genera that have train
boxes (sorted); family scores are sums of member-genus probabilities (configs/detector.yaml:
heads.family = rollup). Specimens never reach here (D-020: pseudo_boxes skips them).

Architecture: torchvision's SSDLite recipe (6 feature maps at 320 px: 20, 10, 5, 3, 2, 1; anchors
[2, 3] at scales 0.2-0.95; 3:1 hard-negative mining; softmax with background) on timm's
mobilenetv4_conv_medium features at stride 16 (160 ch) and 32 (960 ch), plus four torchvision
SSDLite extra blocks. Postprocessing is ours, not torchvision's: SSD.postprocess_detections loops
over every class in Python, which is unusable at 1,362 classes. Ours takes the top-k (anchor,
class) pairs, then class-wise NMS.

Field augmentation (train.aug = field): SSD photometric distort, zoom-out (small subjects at a
distance), IoU crop, flip, then on the 320 px frame: downscale-upscale, motion blur and JPEG,
which a walking phone's video frames have and observation photos lack.

Metrics on val/test are against held-out OWLv2 pseudo-boxes on observation photos: box AP measures
agreement with the labeller plus the genus, not field accuracy (that is the field video set,
D-018). Reported: genus mAP@[.5:.95], AP50, AP75; class-agnostic AP50 ("found the plant"); and
image-level genus top-1/top-5 and family top-1 from the most confident anchor.

  python -m transferner.train.train_detector --name mnv4_ssdlite              # full run (queue it)
  python -m transferner.train.train_detector --name smoke --limit 2048 --epochs 1   # smoke test
Writes artifacts/detector/<name>/{best.pt,last.pt,labels.json}, results/runs/<run>/metrics.csv and a row in
results/tables/detector.csv."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict
from functools import partial

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.ssdlite import SSDLiteHead, _extra_block, _normal_init
from torchvision.ops import batched_nms, box_iou, nms
from torchvision.transforms import v2

from ..data.pseudo_boxes import drop_nested
from ..eval.box_rules import PART_PROMPTS
from ..eval.metrics import coco_map
from ..utils.config import data_root, load
from ..utils.csvlog import RunLog


# ----------------------------------------------------------------------------------------- model
class Backbone(nn.Module):
    """timm MNv4 features at stride 16 and 32, then four SSDLite extra blocks (10 -> 5 -> 3 -> 2 -> 1)."""

    def __init__(self, name: str, pretrained: bool, norm):
        super().__init__()
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(3, 4))
        c4, c5 = self.body.feature_info.channels()
        widths, blocks, c = [512, 256, 256, 128], [], c5
        for w in widths:
            blocks.append(_extra_block(c, w, norm))
            c = w
        self.extra = nn.ModuleList(blocks)
        _normal_init(self.extra)
        self.out_channels = [c4, c5, *widths]
        self.mean = self.body.pretrained_cfg["mean"]
        self.std = self.body.pretrained_cfg["std"]

    def forward(self, x):
        feats = list(self.body(x))
        for b in self.extra:
            feats.append(b(feats[-1]))
        return OrderedDict((str(i), f) for i, f in enumerate(feats))


class SharedGenusHead(nn.Module):
    """SSDLite head with the genus classifier factorised out (D-033). torchvision's SSDLite head has a
    separate classifier per (level, anchor shape): 6 x 6 = 36 weight vectors per genus, each fed a sliver
    of ~70 images per genus, and the large boxes that dominate here are classified from the randomly
    initialised extra blocks. Here, per level, a depthwise 3x3 + 1x1 gives the background logit per anchor
    (whether an anchor fits a box depends on its shape) and a depthwise 3x3 + 1x1 gives a shared-width
    embedding per location; ONE 1x1 genus classifier is shared by all levels and anchors. Output layout
    and loss are SSD's: (B, A, 1 + G) logits with the location's genus logits repeated over its anchors.
    Background bias starts at P(background) = 0.99 (focal-loss prior), so early training is not swamped
    by the 3:1 negatives."""

    def __init__(self, in_channels: list[int], num_anchors: list[int], n_genera: int, norm, embed: int = 256,
                 image_aux: bool = False, image_head: int = 0, presence: bool = False):
        super().__init__()
        from torchvision.models.detection.ssdlite import SSDLiteRegressionHead
        from torchvision.ops.misc import Conv2dNormActivation
        dw = lambda c: Conv2dNormActivation(c, c, kernel_size=3, groups=c, norm_layer=norm,
                                            activation_layer=nn.ReLU6)
        self.num_anchors = num_anchors
        self.regression_head = SSDLiteRegressionHead(in_channels, num_anchors, norm)
        self.bg = nn.ModuleList(nn.Sequential(dw(c), nn.Conv2d(c, a, 1)) for c, a in zip(in_channels, num_anchors))
        self.embed = nn.ModuleList(
            nn.Sequential(dw(c), Conv2dNormActivation(c, embed, kernel_size=1, norm_layer=norm,
                                                      activation_layer=nn.ReLU6)) for c in in_channels)
        self.genus = nn.Conv2d(embed, n_genera, 1)
        # Image-level branch (--aux-image): global-pooled stride-32 features -> same embedding width -> the
        # SAME genus classifier, trained on the photo's genus. Every photo supervises the classifier every
        # step, and it is a cheap whole-frame genus readout (pool + 1x1), NPU-friendly.
        self.image_embed = nn.Sequential(nn.AdaptiveAvgPool2d(1), Conv2dNormActivation(
            in_channels[1], embed, kernel_size=1, norm_layer=None, activation_layer=nn.ReLU6)) if image_aux and not image_head else None
        # Dedicated whole-frame classifier (train_live_head.py, D-036): MobileNetV4's own classifier head
        # (pool -> 1x1 960 -> image_head, BN, ReLU -> classifier), the live label of the app. Replaces the
        # image branch above when set.
        self.image_cls = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels[1], image_head, 1, bias=False), nn.BatchNorm2d(image_head),
            nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Conv2d(image_head, n_genera, 1)) if image_head else None
        # D-053 plant-presence logit (train_live_head --presence-head): one more 1x1 conv on the whole-frame head's
        # hidden layer (after its ReLU, before the dropout), trained "any plant" against plant-free frames, so the
        # app's gate need not read how sure the genus is
        self.presence = nn.Conv2d(image_head, 1, 1) if presence and image_head else None
        if self.presence is not None:
            nn.init.normal_(self.presence.weight, std=0.01)
            nn.init.zeros_(self.presence.bias)
        _normal_init(self.bg)
        _normal_init(self.embed)
        nn.init.normal_(self.genus.weight, std=0.01)
        nn.init.zeros_(self.genus.bias)
        for s in self.bg:
            nn.init.constant_(s[-1].bias, math.log(n_genera) + math.log(99.0))

    def forward(self, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        logits = []
        for f, bg, em, a in zip(feats, self.bg, self.embed, self.num_anchors):
            b = bg(f)                                                    # (B, a, H, W)
            g = self.genus(em(f))                                        # (B, G, H, W)
            B, G, H, W = g.shape
            b = b.permute(0, 2, 3, 1).reshape(B, H * W, a, 1)
            g = g.permute(0, 2, 3, 1).reshape(B, H * W, 1, G).expand(B, H * W, a, G)
            logits.append(torch.cat([b, g], -1).reshape(B, H * W * a, G + 1))
        out = {"bbox_regression": self.regression_head(feats), "cls_logits": torch.cat(logits, 1)}
        if self.presence is not None:
            hid = self.image_cls[:4](feats[1])                                # pool, 1x1, BN, ReLU
            out["image_logits"] = self.image_cls[4:](hid).flatten(1)          # dropout, classifier: image_logits()
            out["presence_logit"] = self.presence(hid).flatten()
        elif self.image_embed is not None or self.image_cls is not None:
            out["image_logits"] = self.image_logits(feats)
        return out

    def image_logits(self, feats: list[torch.Tensor]) -> torch.Tensor:
        """(B, G) whole-frame genus logits from the stride-32 features."""
        if self.image_cls is not None:
            return self.image_cls(feats[1]).flatten(1)
        return self.genus(self.image_embed(feats[1])).flatten(1)


def build(n_genera: int, backbone: str, size: int, pretrained: bool = True, head: str = "ssdlite",
          image_aux: bool = False, image_head: int = 0, min_ratio: float = 0.2, presence: bool = False) -> SSD:
    """min_ratio: the smallest anchor scale (share of the frame side). 0.2 = 90 px at 448, which no box under 2% of
    the frame reaches at IoU 0.5 (D-046 mining); the app decodes against the anchors in the sidecar."""
    norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    body = Backbone(backbone, pretrained, norm)
    anchors = DefaultBoxGenerator([[2, 3] for _ in range(6)], min_ratio=min_ratio, max_ratio=0.95)
    if head == "shared":
        h = SharedGenusHead(body.out_channels, anchors.num_anchors_per_location(), n_genera, norm, image_aux=image_aux,
                            image_head=image_head, presence=presence)
    else:
        h = SSDLiteHead(body.out_channels, anchors.num_anchors_per_location(), n_genera + 1, norm)
    return SSD(body, anchors, (size, size), n_genera + 1, image_mean=list(body.mean), image_std=list(body.std),
               head=h)


class ShiftAddDepthwise(nn.Conv2d):
    """Depthwise conv as a sum of k*k shifted, per-channel-scaled views. Same parameters and
    state_dict as nn.Conv2d (export and QAT see a plain conv). Under torch.compile Inductor fuses
    the taps into one Triton kernel per direction. On this ROCm stack MIOpen runs depthwise convs
    through per-group Winograd or naive kernels (17 ms fwd+bwd for 48 ch at 80x80, batch 64,
    about 100x the memory-bandwidth bound), and they took ~45% of each training step."""

    def forward(self, x):
        k, s, p = self.kernel_size[0], self.stride[0], self.padding[0]
        _, c, h, w = x.shape
        ho, wo = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
        xp = F.pad(x, (p, p, p, p))
        wt = self.weight.to(x.dtype).view(c, k * k)
        y = None
        for i in range(k):
            for j in range(k):
                t = xp[:, :, i:i + s * (ho - 1) + 1:s, j:j + s * (wo - 1) + 1:s] * wt[:, i * k + j].view(1, c, 1, 1)
                y = t if y is None else y + t
        if self.bias is not None:
            y = y + self.bias.to(x.dtype).view(1, c, 1, 1)
        return y


def use_shift_add_depthwise(model: nn.Module) -> int:
    """Swap the class of every plain depthwise nn.Conv2d (square kernel, zero symmetric padding,
    no dilation) to ShiftAddDepthwise in place; returns how many were swapped."""
    n = 0
    for m in model.modules():
        if (type(m) is nn.Conv2d and m.groups == m.in_channels == m.out_channels and m.groups > 1
                and m.kernel_size[0] == m.kernel_size[1] and m.stride[0] == m.stride[1]
                and isinstance(m.padding, tuple) and m.padding[0] == m.padding[1]
                and m.dilation == (1, 1) and m.padding_mode == "zeros"):
            m.__class__ = ShiftAddDepthwise
            n += 1
    return n


def python_headers_for_triton() -> None:
    """Triton's launcher compiles a C helper against Python.h. .venv runs on the system Python 3.12,
    whose headers (python3.12-dev) are not installed, so borrow a uv-managed CPython 3.12's headers
    (`uv python install 3.12`, no sudo, nothing system-wide). Same minor version, same C API."""
    import glob
    import os
    import sys
    import sysconfig
    if os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
        return
    v = f"{sys.version_info.major}.{sys.version_info.minor}"
    hits = sorted(glob.glob(os.path.expanduser(f"~/.local/share/uv/python/cpython-{v}.*/include/python{v}")))
    if not hits:
        raise RuntimeError(f"torch.compile needs Python.h: run `uv python install {v}` or pass --no-compile")
    os.environ["C_INCLUDE_PATH"] = os.pathsep.join(filter(None, [hits[-1], os.environ.get("C_INCLUDE_PATH")]))


class Net(nn.Module):
    """Backbone + head as one module, the unit that is torch.compile'd (loss and postprocessing stay eager)."""

    def __init__(self, ssd: SSD):
        super().__init__()
        self.backbone, self.head = ssd.backbone, ssd.head

    def forward(self, x):
        return self.head(list(self.backbone(x).values()))


def forward_raw(net: nn.Module, x: torch.Tensor):
    """Normalised (B, 3, S, S) input -> head outputs {'bbox_regression', 'cls_logits'}."""
    return net(x)


def anchors_for(model: SSD, size: int, dev) -> torch.Tensor:
    with torch.no_grad():
        was = model.training
        x0 = torch.zeros(1, 3, size, size, device=dev)
        feats = list(model.backbone.eval()(x0).values())
        model.backbone.train(was)
        return model.anchor_generator(ImageList(x0, [(size, size)]), feats)[0]


def anchor_levels(model: SSD, size: int, dev) -> torch.Tensor:
    """(A,) feature-level index of each anchor, in anchors_for order (DefaultBoxGenerator emits level by level)."""
    with torch.no_grad():
        was = model.training
        feats = list(model.backbone.eval()(torch.zeros(1, 3, size, size, device=dev)).values())
        model.backbone.train(was)
    k = model.anchor_generator.num_anchors_per_location()
    return torch.cat([torch.full((f.shape[-2] * f.shape[-1] * n,), i, dtype=torch.long, device=dev)
                      for i, (f, n) in enumerate(zip(feats, k))])


def atss_positives(gt: torch.Tensor, valid: torch.Tensor, anchors0: torch.Tensor, iou: torch.Tensor,
                   levels: torch.Tensor, k: int = 9) -> torch.Tensor:
    """D-053: ATSS assignment (Zhang et al. 2020) -> (B, G, A) positive mask. Per GT, the k anchors per feature level
    whose centres are nearest the GT's centre are candidates; a candidate is positive when its IoU is at least the mean
    + std of the candidates' IoUs and its centre lies inside the GT. A small GT gets the few anchors that fit it best
    instead of only its forced best match; a large one gets about what IoU 0.5 gives it."""
    gc = (gt[..., :2] + gt[..., 2:]) / 2                                             # (B, G, 2)
    ac = (anchors0[:, :2] + anchors0[:, 2:]) / 2                                     # (A, 2)
    dist = (gc[..., None, :] - ac).pow(2).sum(-1)                                    # (B, G, A)
    cand = torch.zeros_like(iou, dtype=torch.bool)
    for lv in range(int(levels.max()) + 1):
        idx = (levels == lv).nonzero(as_tuple=True)[0]
        top = dist[..., idx].topk(min(k, len(idx)), dim=-1, largest=False).indices
        cand.scatter_(-1, idx[top], True)
    cand &= valid[..., None]
    ic = torch.where(cand, iou, torch.zeros_like(iou))
    n = cand.sum(-1).clamp(min=1)
    mean = ic.sum(-1) / n
    std = ((torch.where(cand, iou - mean[..., None], torch.zeros_like(iou)) ** 2).sum(-1) / (n - 1).clamp(min=1)).sqrt()
    inside = ((ac[:, 0] > gt[..., 0, None]) & (ac[:, 0] < gt[..., 2, None]) &
              (ac[:, 1] > gt[..., 1, None]) & (ac[:, 1] < gt[..., 3, None]))
    return cand & inside & (iou >= (mean + std)[..., None])


MINE_PROTECT_AREA = 16.0    # mine_protect_px: protected anchors are at most this x the small GT's area (D-053)


def ssd_loss_batched(model: SSD, out, anchors0: torch.Tensor, targets, iou_thresh: float = 0.5,
                     neg_floor: int = 0, inside_ignore: float = 0.0, part_negatives: float = 0.0,
                     stats: dict | None = None, mine_protect: float = 0.0, neg_floor_empty: bool = False,
                     assign: str = "iou", levels: torch.Tensor | None = None, atss_k: int = 9,
                     mine_protect_px: float = 0.0, atss_max_px: float = 64.0):
    """torchvision's SSD matching + loss (SSDMatcher at 0.5, smooth-L1 on encoded boxes, softmax CE with
    3:1 hard-negative mining, both normalised by the foreground count) for one shared anchor set, vectorised
    over the batch. torchvision loops over images and launches ~700 small kernels per step of 64 (87 ms vs
    30 ms fwd+bwd); losses and gradients are identical to ssd_loss (torchvision's compute_loss) on random
    batches, images without boxes included, at the defaults below.
    D-044 options (read-only audit detector_training-01/06):
      neg_floor      each image mines max(3 x positives, neg_floor) hard negatives, so a plant-free frame
                     (no boxes) finally contributes "no plant here" (at 0 it contributes nothing)
      inside_ignore  unmatched anchors with at least this share of their area inside a GT box are not mined
                     as negatives (78% of hard negatives sat on the plant itself)
      targets[i]["box_loss"] = False   the image contributes neither positives nor negatives (vascular
                     full-frame fallback boxes, which are often wrong)
    D-046 options (Open Images plant boxes):
      label -1       a class-agnostic positive (a whole plant of unknown genus): its classification loss is
                     -log(1 - P(background)) = -log sum_g P(g), so it teaches objectness and leaves the genus free
      targets[i]["ignore"]     (K, 4) boxes whose anchors are never negatives (IoU >= 0.4 or half inside): group
                     boxes (tree lines, hedges) and per-flower boxes
      targets[i]["negatives"] = False   positives only: no hard negatives in this image (plants may be unboxed)
    D-051 option (part negatives; needs inside_ignore > 0):
      part_negatives R > 0 with targets[i]["whole"], a (G_i,) bool per box: inside a box flagged True (a large
                     whole-plant target, chosen by the caller), an anchor at least inside_ignore inside it stays
                     blocked only if its area is >= R x the box's area; a smaller one (a leaf or flower of that
                     plant) can be mined as a hard negative. Unflagged boxes, ignore regions and positives keep
                     their rules, so an anchor inside a flagged box and also inside an unflagged one stays
                     blocked. At R = 0, or with no box flagged, the loss is today's, bit for bit.
    D-053 options (2026-12-01 audit: small plants score low; at both defaults the loss is today's, bit for bit):
      mine_protect   T > 0: an unmatched anchor with IoU >= T against a GT, or holding >= half of a GT's area, is
                     never mined. A GT smaller than the smallest anchor (45 px at 448) has one positive (its forced
                     best anchor) and no anchor half inside it, so inside_ignore protects nothing around it: the
                     neighbours that see the same plant were its hardest negatives. Anchors part_negatives lets be
                     mined (a part-sized anchor inside a flagged whole plant) stay minable.
      mine_protect_px  S > 0 limits mine_protect to small plants, its purpose: only GTs with sqrt(area) < S px, and only
                     anchors with at most MINE_PROTECT_AREA x the GT's area. Without it (the D-053 m1-m4 arms) every
                     anchor holding half of any GT is protected, the whole-frame anchor included, and IoU 0.3-0.5
                     enclosing anchors of large plants too: m1 drew 2,132 more false 'fills the frame' brackets on val
                     and lost small-plant hits (-37 under 25% of the frame).
      assign         "iou" (SSD: IoU >= iou_thresh, plus each GT's best anchor) or "atss" (atss_positives, with the
                     anchors' feature levels in `levels`; each GT still keeps its best anchor) or "atss_small": the
                     IoU >= iou_thresh positives of every GT, plus the ATSS positives of GTs with sqrt(area) <
                     atss_max_px. Plain ATSS gives a 24-45 px plant 6-7 positives instead of its one forced anchor,
                     but it also halves the positives of plants over ~8% of the frame (13.7 -> 6.5 at 128 px) and
                     swaps half of a 45-90 px plant's IoU >= 0.5 anchors for IoU ~0.35 ones (D-053 arms at/at_s1:
                     Open Images < 0.5% of the frame 8-10 -> 30-34 hits, real val whole-plant hits -141 to -300 at
                     matched precision, 'no box at all' on plants >= 25% of the frame up a third). "atss_oi":
                     atss_small for class-agnostic GTs only (label -1, the Open Images stream's human boxes). The
                     OWLv2 boxes under 64 px that training keeps are mostly single flowers, leaves and fruit (train,
                     after drop_nested, under 2% of the photo: 14.0k 'a wildflower', 7.3k 'a leaf', 1.9k 'a fruit',
                     0.7k 'a flower', against 629 boxes with a whole-plant prompt); atss_small taught those, and on
                     real val its extra false boxes were nearly all under 2% of the frame, most on a flower or leaf
                     inside the photographed plant (D-053 as/as_s1).
      neg_floor_empty  neg_floor applies only to images without a positive (plant-free frames); an image with
                     positives mines 3 x its positives, as torchvision's SSD (the floor of 32 bound on 79% of
                     real photos: 32 negatives against one small plant).
    stats: if a dict, it receives the (B, A) masks "blocked" (never mined) and "hard" (mined), and "n_neg"."""
    reg, logits = out["bbox_regression"].float(), out["cls_logits"].float()
    B, A, C = logits.shape
    G = max(1, max(len(t["boxes"]) for t in targets))
    gt = anchors0.new_zeros(B, G, 4)
    lab = torch.zeros(B, G, dtype=torch.int64, device=anchors0.device)
    valid = torch.zeros(B, G, dtype=torch.bool, device=anchors0.device)
    for i, t in enumerate(targets):
        n = len(t["boxes"])
        gt[i, :n], lab[i, :n], valid[i, :n] = t["boxes"], t["labels"], True
    iou = box_iou(gt.view(-1, 4), anchors0).view(B, G, A).masked_fill(~valid[..., None], -1.0)
    if assign in ("atss", "atss_small", "atss_oi"):
        assert levels is not None and len(levels) == A, f"assign='{assign}' needs each anchor's feature level"
        pos = atss_positives(gt, valid, anchors0, iou, levels, atss_k)
        if assign in ("atss_small", "atss_oi"):
            wh = (gt[..., 2:] - gt[..., :2]).clamp(min=0)
            small = (wh[..., 0] * wh[..., 1]).sqrt() < atss_max_px                    # (B, G)
            if assign == "atss_oi":
                small = small & (lab < 0)                                 # class-agnostic (Open Images) GTs only
            pos = (pos & small[..., None]) | (iou >= iou_thresh)
        best_v, matched = iou.masked_fill(~pos, -1.0).max(1)              # an anchor positive for two GTs: higher IoU
        matched = matched.masked_fill(best_v < 0, -1)
    else:
        assert assign == "iou", assign
        best_v, matched = iou.max(1)                                      # best GT per anchor
        matched = matched.masked_fill(best_v < iou_thresh, -1)
    best_a = iou.argmax(2)                                                # every GT keeps its best anchor
    bi, gi = valid.nonzero(as_tuple=True)
    matched[bi, best_a[bi, gi]] = gi
    fg = matched >= 0
    n_fg = int(fg.sum())
    m = matched.clamp(min=0)
    fb, fa = fg.nonzero(as_tuple=True)
    target = model.box_coder.encode_single(gt[fb, m[fb, fa]], anchors0[fa])
    bbox = F.smooth_l1_loss(reg[fb, fa], target, reduction="sum")
    cls_t = torch.where(fg, lab.gather(1, m), 0)
    agn = cls_t < 0                                                       # class-agnostic positives (label -1)
    cls = F.cross_entropy(logits.view(-1, C), cls_t.clamp(min=0).view(-1), reduction="none").view(B, A)
    if agn.any():
        cls = torch.where(agn, torch.logsumexp(logits, -1) - torch.logsumexp(logits[..., 1:], -1), cls)
    n_neg = model.neg_to_pos_ratio * fg.sum(1, keepdim=True)
    if neg_floor:
        n_neg = (torch.where(fg.sum(1, keepdim=True) == 0, n_neg.clamp(min=neg_floor), n_neg) if neg_floor_empty
                 else n_neg.clamp(min=neg_floor))
    blocked = fg
    K = max((len(t["ignore"]) for t in targets if t.get("ignore") is not None), default=0)
    if K:
        ig = anchors0.new_zeros(B, K, 4)
        igv = torch.zeros(B, K, dtype=torch.bool, device=anchors0.device)
        for i, t in enumerate(targets):
            if t.get("ignore") is not None and len(t["ignore"]):
                ig[i, :len(t["ignore"])], igv[i, :len(t["ignore"])] = t["ignore"], True
        a = anchors0
        iou_ig = box_iou(ig.view(-1, 4), a).view(B, K, A).masked_fill(~igv[..., None], 0)
        ix = (torch.minimum(ig[..., None, 2], a[:, 2]) - torch.maximum(ig[..., None, 0], a[:, 0])).clamp(min=0)
        iy = (torch.minimum(ig[..., None, 3], a[:, 3]) - torch.maximum(ig[..., None, 1], a[:, 1])).clamp(min=0)
        ioa_ig = (ix * iy / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])).clamp(min=1e-6)).masked_fill(~igv[..., None], 0)
        blocked = blocked | (iou_ig.amax(1) >= 0.4) | (ioa_ig.amax(1) >= 0.5)
    no_neg = torch.tensor([not t.get("negatives", True) for t in targets], device=anchors0.device)
    if no_neg.any():
        n_neg = n_neg.masked_fill(no_neg[:, None], 0)
    if inside_ignore > 0:
        a = anchors0
        ix = (torch.minimum(gt[..., None, 2], a[:, 2]) - torch.maximum(gt[..., None, 0], a[:, 0])).clamp(min=0)
        iy = (torch.minimum(gt[..., None, 3], a[:, 3]) - torch.maximum(gt[..., None, 1], a[:, 1])).clamp(min=0)
        ioa = (ix * iy / ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])).clamp(min=1e-6)).masked_fill(~valid[..., None], 0)
        wh = None
        if part_negatives > 0:
            wh = torch.zeros(B, G, dtype=torch.bool, device=anchors0.device)
            for i, t in enumerate(targets):
                w = t.get("whole")
                if w is not None and len(w):
                    assert len(w) == len(t["boxes"]), "targets[i]['whole'] needs one flag per box"
                    wh[i, :len(w)] = w
        if wh is not None and wh.any():
            a_area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])                          # (A,)
            g_area = (gt[..., 2] - gt[..., 0]) * (gt[..., 3] - gt[..., 1])              # (B, G)
            part = wh[..., None] & (a_area < part_negatives * g_area[..., None])        # (B, G, A)
            blocked = blocked | ((ioa >= inside_ignore) & ~part).any(1)
        else:
            blocked = blocked | (ioa.amax(1) >= inside_ignore)
    if mine_protect > 0:
        a = anchors0
        ix = (torch.minimum(gt[..., None, 2], a[:, 2]) - torch.maximum(gt[..., None, 0], a[:, 0])).clamp(min=0)
        iy = (torch.minimum(gt[..., None, 3], a[:, 3]) - torch.maximum(gt[..., None, 1], a[:, 1])).clamp(min=0)
        g_area = ((gt[..., 2] - gt[..., 0]) * (gt[..., 3] - gt[..., 1])).clamp(min=1e-6)
        prot = (iou >= mine_protect) | (ix * iy / g_area[..., None] >= 0.5)                # (B, G, A); padding: iou -1, area 0
        prot = prot & valid[..., None]
        if mine_protect_px > 0:                                                            # only small GTs, own scale
            an_area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
            prot = prot & (g_area.sqrt() < mine_protect_px)[..., None] & (an_area <= MINE_PROTECT_AREA * g_area[..., None])
        if part_negatives > 0 and inside_ignore > 0 and wh is not None and wh.any():
            prot = prot & ~part
        blocked = blocked | prot.any(1)
    off = torch.tensor([not t.get("box_loss", True) for t in targets], device=anchors0.device)
    if off.any():
        n_neg = n_neg.masked_fill(off[:, None], 0)
    neg = cls.detach().masked_fill(blocked, -float("inf"))
    _, idx = neg.sort(1, descending=True)
    hard = (idx.sort(1)[1] < n_neg) & ~blocked
    if stats is not None:
        stats.update(blocked=blocked, hard=hard, n_neg=n_neg)
    N = max(1, n_fg)
    return bbox / N, (cls[fg].sum() + cls[hard].sum()) / N


def ssd_loss(model: SSD, out, anchors, targets):
    matched = []
    for a, t in zip(anchors, targets):
        if t["boxes"].numel() == 0:
            matched.append(torch.full((a.size(0),), -1, dtype=torch.int64, device=a.device))
        else:
            matched.append(model.proposal_matcher(box_iou(t["boxes"], a)))
    out = {k: v.float() for k, v in out.items()}
    losses = model.compute_loss(targets, out, anchors, matched)
    return losses["bbox_regression"], losses["classification"]


@torch.no_grad()
def detect(box_coder, out, anchors0: torch.Tensor, size: int, topk: int = 300, max_det: int = 100,
           thresh: float = 0.01, iou: float = 0.55):
    """Per image: class-aware detections (top-k anchor x genus pairs -> class-wise NMS), class-agnostic
    detections scored by objectness 1 - P(background) (NMS), and the genus distribution (normalised over
    genera) at the anchor with the highest objectness. The best single genus probability would be a poor
    objectness score: spread over 1,362 genera it mostly measures genus confusion, not plant vs background."""
    full = out["cls_logits"].float().softmax(-1)
    probs = full[..., 1:]                                                # (B, A, G), background dropped
    B, A, G = probs.shape
    boxes = box_coder.decode_single(out["bbox_regression"].float().reshape(-1, 4),
                                          anchors0.repeat(B, 1)).reshape(B, A, 4).clamp(0, size)
    best = 1.0 - full[..., 0]                                            # objectness (B, A)
    top_anchor = best.argmax(1)
    ar = torch.arange(B, device=probs.device)
    dist = probs[ar, top_anchor] / best[ar, top_anchor, None].clamp(min=1e-12)   # (B, G)
    res = []
    for i in range(B):
        s, idx = probs[i].flatten().topk(topk)
        a, g = idx // G, idx % G
        m = s >= thresh
        a, g, s = a[m], g[m], s[m]
        k = batched_nms(boxes[i, a], s, g, iou)[:max_det]
        sa, aa = best[i].topk(topk)
        ka = nms(boxes[i, aa], sa, iou)[:max_det]
        res.append({"box": boxes[i, a[k]].cpu().numpy(), "genus": g[k].cpu().numpy(), "score": s[k].cpu().numpy(),
                    "abox": boxes[i, aa[ka]].cpu().numpy(), "ascore": sa[ka].cpu().numpy()})
    return res, dist


# ------------------------------------------------------------------------------------------ data
def motion_kernel(k: int, angle: float) -> torch.Tensor:
    ker = torch.zeros(k, k)
    c = (k - 1) / 2
    t = torch.linspace(-c, c, 4 * k)
    xs = (c + t * math.cos(angle)).round().long().clamp(0, k - 1)
    ys = (c + t * math.sin(angle)).round().long().clamp(0, k - 1)
    ker[ys, xs] = 1.0
    return ker / ker.sum()


def low_light(img: torch.Tensor) -> torch.Tensor:
    """uint8 (3, S, S) -> a phone's low-light frame: the scene at 15-60% of the light, sensor noise, then the
    auto-exposure gain back up (amplifying the noise), a slight warm or cool cast, and lifted blacks."""
    f = float(torch.empty(()).uniform_(0.15, 0.6))
    x = img.float() * f
    x = x + torch.randn_like(x) * float(torch.empty(()).uniform_(1.0, 4.0))
    x = x / f * float(torch.empty(()).uniform_(0.6, 1.0))
    x = x * torch.empty(3, 1, 1).uniform_(0.9, 1.1) + float(torch.empty(()).uniform_(0, 12))
    return x.round().clamp(0, 255).byte()


def field_degrade(img: torch.Tensor, size: int, low_light_p: float = 0.0) -> torch.Tensor:
    """uint8 (3, S, S) -> walking-video artefacts: low light (when low_light_p), downscale-upscale, motion
    blur, JPEG."""
    if low_light_p and torch.rand(()) < low_light_p:
        img = low_light(img)
    if torch.rand(()) < 0.25:
        f = float(torch.empty(()).uniform_(0.3, 0.7))
        x = img[None].float()
        x = F.interpolate(x, size=max(8, int(size * f)), mode="bilinear", antialias=True, align_corners=False)
        img = F.interpolate(x, size=size, mode="bilinear", align_corners=False)[0].round().clamp(0, 255).byte()
    if torch.rand(()) < 0.25:
        k = int(torch.randint(1, 5, ())) * 2 + 1                         # 3, 5, 7, 9
        ker = motion_kernel(k, float(torch.rand(())) * math.pi).expand(3, 1, k, k)
        img = F.conv2d(img[None].float(), ker, padding=k // 2, groups=3)[0].round().clamp(0, 255).byte()
    if torch.rand(()) < 0.3:
        img = v2.JPEG((30, 90))(img)
    return img


def white_balance(img: torch.Tensor) -> torch.Tensor:
    """uint8 (3, H, W) -> the same scene under a random illuminant between ~2,500 K (warm: flashlight, low sun)
    and ~7,500 K (cool: shade, overcast), as per-channel gains with the mean brightness kept."""
    t = float(torch.empty(()).uniform_(-1.0, 1.0))                     # -1 warm ... +1 cool
    gains = torch.tensor([1.0 - 0.28 * t, 1.0, 1.0 + 0.35 * t]).view(3, 1, 1)
    gains = gains / gains.mean()
    return (img.float() * gains).round().clamp(0, 255).byte()


def photometric(kind: str):
    """'ssd': torchvision's SSD distortion, which also permutes the RGB channels in ~42% of views (the audit
    found the live model had learned to ignore red vs blue fruit). 'jitter' (D-044): brightness/contrast/
    saturation and a small hue shift only; white balance is applied separately (white_balance)."""
    if kind == "ssd":
        return v2.RandomPhotometricDistort(p=0.5)
    return v2.RandomApply([v2.ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5, hue=0.02)], p=0.5)


WHOLE_BIT = 1 << 24          # a label bit marking a whole-plant target while it rides through the crop (D-051)
PART_BIT = 1 << 25           # a label bit marking a part-prompt box while it rides through the crop (D-053)


class BoxSet(Dataset):
    def __init__(self, root, items: list, size: int, train: bool, low_light_p: float = 0.0, photo: str = "ssd",
                 zoom_out: bool = True, wb_p: float = 0.0, ignore: dict | None = None, whole: dict | None = None,
                 zoom_fn=None, hr=None, part: dict | None = None, part_ignore: float = 0.0):
        """ignore: {path: frac boxes} that are neither positive nor negative for the SSD loss (D-046b: boxes the
        BioCLIP check rejected on photos that keep others); they ride through the same crop as the targets.
        whole: {path: bool per target box (as in items)}, True for a whole-plant target (load_items(whole=...));
        sample_whole() returns the flags of the boxes that survive the crop (D-051 part negatives).
        zoom_fn: (uint8 image, pixel xyxy boxes) -> (image, boxes), a zoom-out of train views that replaces
        RandomZoomOut's flat fill (D-051: the flat fill's hard edges taught the model not to box a hard-edged photo).
        hr: {stored path: path of a verified higher-resolution copy of the same image} (anything with .get, e.g.
        train_live_head.HrCopies; --images-hr): a listed photo is decoded from its copy, which its fractional boxes
        and ignore boxes fit unchanged; every other photo from its stored path. ignore and whole stay keyed by the
        stored path. None: the stored path always (the code before --images-hr).
        part, part_ignore (D-053 --part-ignore-below): part = {path: bool per target box (as in items)}, True for a box
        whose OWLv2 prompt is a part or ambiguous ('a leaf', 'a flower', 'a fruit', 'a tree trunk', 'a wildflower';
        load_items(part=...)); with part_ignore F > 0, such a box covering under F of the training view after the crop
        becomes an ignore box (neither positive nor negative). At F = 0 sampling is today's, bit for bit."""
        self.root, self.items, self.size, self.train, self.low_light_p = root, items, size, train, low_light_p
        self.hr = hr
        self.zoom_fn = zoom_fn if train else None
        if self.zoom_fn is not None:
            zoom_out = False
        self.wb_p, self.ignore, self.whole = wb_p, ignore or {}, whole or {}
        self.part, self.part_ignore = part or {}, part_ignore
        if train:
            self.tf = v2.Compose([
                photometric(photo),
                *([v2.RandomZoomOut(fill={tv_tensors.Image: (124, 116, 104), "others": 0}, side_range=(1.0, 3.0), p=0.3)] if zoom_out else []),
                v2.RandomIoUCrop(),
                v2.RandomHorizontalFlip(),
                v2.Resize((size, size), antialias=True),
                v2.SanitizeBoundingBoxes(min_size=2),
            ])
        else:
            self.tf = v2.Resize((size, size), antialias=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.sample(i)[:4]

    def sample(self, i):
        """-> img, boxes, labels, image genus label, ignore boxes (pixels; empty without self.ignore)."""
        return self.sample_whole(i)[:5]

    def sample_whole(self, i):
        """sample(), plus one bool per returned box: a whole-plant target (all False for photos not in self.whole).
        The flag rides through the crop and flip as a high label bit (WHOLE_BIT), as ignore boxes ride as label 0
        (D-049); the transforms never read label values, so the image, boxes and labels are those of sample()."""
        path, frac, lab = self.items[i]
        src = path if self.hr is None else self.hr.get(path, path)
        img = decode_image(str(self.root / src), mode=ImageReadMode.RGB)
        h, w = img.shape[-2:]
        ig = self.ignore.get(path)
        n_ig = 0 if ig is None else len(ig)
        wh = self.whole.get(path)
        if wh is not None:
            assert len(wh) == len(lab), f"{path}: {len(wh)} whole-plant flags for {len(lab)} boxes"
            lab_t = np.where(wh, lab | WHOLE_BIT, lab)
        else:
            lab_t = lab
        pt = self.part.get(path) if self.part_ignore > 0 else None
        if pt is not None:
            assert len(pt) == len(lab), f"{path}: {len(pt)} part flags for {len(lab)} boxes"
            lab_t = np.where(pt, lab_t | PART_BIT, lab_t)
        allf = np.concatenate([frac, ig]).astype(np.float32) if n_ig else frac
        alll = np.concatenate([lab_t, np.zeros(n_ig, lab.dtype)]) if n_ig else lab_t    # 0 marks an ignore box
        px = torch.tensor(allf) * torch.tensor([w, h, w, h])
        if self.zoom_fn is not None:
            img, px = self.zoom_fn(img, px)
            h, w = img.shape[-2:]
        boxes = tv_tensors.BoundingBoxes(px, format="XYXY", canvas_size=(h, w))
        img, tgt = self.tf(tv_tensors.Image(img), {"boxes": boxes, "labels": torch.as_tensor(alll)})
        img = img.as_subclass(torch.Tensor)
        if self.train:
            if self.wb_p and float(torch.rand(())) < self.wb_p:
                img = white_balance(img)
            img = field_degrade(img, self.size, self.low_light_p)
        b, l = tgt["boxes"].as_subclass(torch.Tensor).float(), tgt["labels"].long()
        m = l == 0
        if pt is not None:                                  # small part boxes join the ignore boxes
            m = m | (((l & PART_BIT) != 0) & ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) < self.part_ignore * self.size ** 2))
            l = l & ~PART_BIT
        if wh is None:
            return img, b[~m], l[~m], int(lab[0]), b[m], torch.zeros(int((~m).sum()), dtype=torch.bool)
        whole = (l & WHOLE_BIT) != 0
        l = l & ~WHOLE_BIT
        return img, b[~m], l[~m], int(lab[0]), b[m], whole[~m]


def collate(batch):
    """-> uint8 images (B, 3, S, S), per-image boxes and labels (1 + genus), image genus label (B,) (1 + genus)."""
    imgs, boxes, labels, genus = zip(*batch)
    return torch.stack(imgs), list(boxes), list(labels), torch.tensor(genus)


def load_items(root, boxes_path: str, fallback: str, limit: int, seed: int, genera: list | None = None,
               whole: dict | None = None, whole_excl: tuple = (), part: dict | None = None, part_prompts: tuple = ()):
    """-> genera (sorted, train), family_of (per genus), {split: [(path, frac boxes, labels)]}, image genus per split.
    genera: a fixed genus list (a trained checkpoint's labels.json); photos of other genera are dropped.
    whole: if a dict, it is filled with {path: bool per box, aligned with the item's boxes}: True where the box's
    OWLv2 prompt is a whole-plant prompt, i.e. not a part (eval/box_rules.PART_PROMPTS, the Y2 split: a leaf, a
    flower, a fruit, a tree trunk) and not a full-frame fallback box (D-051 part negatives). whole_excl: prompts that
    are not flagged either (D-051 variant V2: "a wildflower", mostly single flower heads by eye).
    part: if a dict, it is filled likewise with True where the prompt is in part_prompts and the box is not a fallback
    (D-053 --part-ignore-below)."""
    bx = pd.read_parquet(root / boxes_path)
    ex_p = root / "manifests/exclude_uuids.parquet"            # D-045: homonym (wrong-species) rows
    if ex_p.exists():
        bx = bx[~bx.uuid.isin(set(pd.read_parquet(ex_p, columns=["uuid"]).uuid))]
    if fallback == "drop":
        bx = bx[~bx.fallback]
    bx = drop_nested(bx)
    img = pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"])
    bx = bx.merge(img, on="uuid")
    if genera is None:
        genera = sorted(bx.loc[bx.split == "train", "genus"].unique())
        fam = bx.drop_duplicates("genus").set_index("genus").family
    else:
        genera = list(genera)
        fam = pd.read_parquet(root / "manifests/species.parquet", columns=["genus", "family"]).drop_duplicates("genus").set_index("genus").family
    gi = {g: i for i, g in enumerate(genera)}
    families = sorted(fam[genera].unique())
    fi = {f: i for i, f in enumerate(families)}
    family_of = np.array([fi[fam[g]] for g in genera])
    unseen = ~bx.genus.isin(gi)
    if unseen.any():
        print(f"dropping {bx[unseen].uuid.nunique():,} val/test images of {bx[unseen].genus.nunique()} genera "
              f"with no train boxes", flush=True)
    bx = bx[~unseen].copy()
    bx["label"] = bx.genus.map(gi) + 1                                     # 0 = background
    splits = {}
    for split, d in bx.groupby("split", sort=False):
        d = d.sort_values("uuid", kind="stable")
        u, start = np.unique(d.uuid.to_numpy(), return_index=True)
        if limit:
            keep = np.random.default_rng(seed).permutation(len(u))[:limit if split == "train" else limit // 4]
            sel = np.zeros(len(u), bool)
            sel[keep] = True
        else:
            sel = np.ones(len(u), bool)
        xy = d[["x0", "y0", "x1", "y1"]].to_numpy(np.float32)
        lab = d.label.to_numpy()
        path = d.path.to_numpy()
        end = np.append(start[1:], len(d))
        splits[split] = [(path[s], xy[s:e], lab[s:e]) for s, e, k in zip(start, end, sel) if k]
        if whole is not None:
            wh = (d.prompt.notna() & ~d.prompt.isin(PART_PROMPTS) & ~d.prompt.isin(whole_excl)
                  & ~d.fallback.astype(bool)).to_numpy()
            whole.update({path[s]: wh[s:e] for s, e, k in zip(start, end, sel) if k})
        if part is not None:
            pt = (d.prompt.isin(part_prompts) & ~d.fallback.astype(bool)).to_numpy()
            part.update({path[s]: pt[s:e] for s, e, k in zip(start, end, sel) if k})
    return genera, family_of, families, splits


def nested_whole_boxes(root, boxes_path: str, fallback: str, paths: set) -> dict:
    """D-051 variant V1: the whole-plant OWLv2 boxes that drop_nested removes (>= 90% inside a larger kept box), as
    {path: frac boxes} for the given photos. Part negatives would otherwise mine them as background; passed as ignore
    regions they are neither positive nor negative (a small separate plant inside a shrub's box is not taught as
    'not a plant'). Same row filters as load_items."""
    bx = pd.read_parquet(root / boxes_path)
    ex_p = root / "manifests/exclude_uuids.parquet"
    if ex_p.exists():
        bx = bx[~bx.uuid.isin(set(pd.read_parquet(ex_p, columns=["uuid"]).uuid))]
    if fallback == "drop":
        bx = bx[~bx.fallback]
    bx = bx.reset_index(drop=True)
    dropped = bx.drop(drop_nested(bx).index)
    dropped = dropped[dropped.prompt.notna() & ~dropped.prompt.isin(PART_PROMPTS) & ~dropped.fallback.astype(bool)]
    dropped = dropped.merge(pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"]), on="uuid")
    dropped = dropped[dropped.path.isin(paths)]
    return {p: d[["x0", "y0", "x1", "y1"]].to_numpy(np.float32) for p, d in dropped.groupby("path", sort=False)}


# ------------------------------------------------------------------------------------------ eval
def app_boxes(box: np.ndarray, score: np.ndarray, size: int, contain: float = 0.8, max_boxes: int = 4,
              exempt_fill: float = 0.8, outer_ratio: float = 0.0):
    """core/Live.kt BoxRules.organize without its score thresholds (AP sweeps scores): best first, a box at least
    `contain` inside a kept box is dropped unless that kept box covers >= exempt_fill of the frame (tuning.json
    contain_exempt_fill; > 1 turns the exemption off), at most max_boxes. With outer_ratio > 0 (tuning.json
    contain_outer_ratio, D-051), a box that does not fill the frame (< 80%, fixed) removes the kept boxes at least
    `contain` inside it that it scores >= outer_ratio x. The defaults are app 0.7.2's rule.
    eval/box_rules.py holds the float32 port that the app's Kotlin is checked against."""
    keep = []
    area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def inside(b, o):
        inter = max(0.0, min(b[2], o[2]) - max(b[0], o[0])) * max(0.0, min(b[3], o[3]) - max(b[1], o[1]))
        return inter / area(b) if area(b) > 0 else 0.0
    for i in np.argsort(-score):
        if len(keep) >= max_boxes:
            break
        b = box[i]
        ok = True
        for k in keep:
            o = box[k]
            if area(o) >= exempt_fill * size * size:
                continue
            if inside(b, o) >= contain:
                ok = False
                break
        if not ok:
            continue
        if outer_ratio > 0 and not area(b) >= 0.8 * size * size:
            keep = [k for k in keep if not (inside(box[k], b) >= contain and score[i] >= outer_ratio * score[k])]
        keep.append(i)
    keep = np.array(keep, int)
    return box[keep], score[keep]


def evaluate(model, net, loader, anchors0, size, family_of, dev, mean, std, channels_last, amp, app: bool = False) -> dict:
    """Score the (compiled) PyTorch model; see evaluate_with."""
    model.eval()

    def run(x):
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with amp:
            return forward_raw(net, x)
    try:
        return evaluate_with(run, model.box_coder, loader, anchors0, size, family_of, dev, mean, std, app)
    finally:
        model.train()


@torch.no_grad()
def evaluate_with(run, box_coder, loader, anchors0, size, family_of, dev, mean, std, app: bool = False) -> dict:
    """run(x) -> {'bbox_regression', 'cls_logits'} for normalised (B, 3, S, S) input on dev: the PyTorch
    model, a PT2E-quantized graph or a LiteRT interpreter, all scored by the same postprocessing and metrics."""
    dets = {k: [] for k in ("img", "cls", "score", "box")}
    adets = {k: [] for k in ("img", "score", "box")}
    gts = {k: [] for k in ("img", "cls", "box")}
    top1 = top5 = fam1 = n = 0
    itop1 = itop5 = ifam1 = 0
    fam_t = torch.as_tensor(family_of, device=dev)
    n_fam = int(family_of.max()) + 1
    for imgs, boxes, labels, genus in loader:
        x = ((imgs.to(dev, non_blocking=True).float() / 255) - mean) / std
        out = run(x)
        res, dist = detect(box_coder, out, anchors0, size)
        y = genus.to(dev) - 1                                                  # image genus
        if "image_logits" in out:
            ip = out["image_logits"].float().softmax(-1)
            itop1 += int((ip.argmax(1) == y).sum())
            itop5 += int((ip.topk(5, 1).indices == y[:, None]).any(1).sum())
            ifd = torch.zeros(len(y), n_fam, device=dev).index_add_(1, fam_t, ip)
            ifam1 += int((ifd.argmax(1) == fam_t[y]).sum())
        top1 += int((dist.argmax(1) == y).sum())
        top5 += int((dist.topk(5, 1).indices == y[:, None]).any(1).sum())
        fd = torch.zeros(len(y), n_fam, device=dev).index_add_(1, fam_t, dist)
        fam1 += int((fd.argmax(1) == fam_t[y]).sum())
        for i, r in enumerate(res):
            k = n + i
            dets["img"].append(np.full(len(r["score"]), k)); dets["cls"].append(r["genus"])
            dets["score"].append(r["score"]); dets["box"].append(r["box"])
            ab, asc = app_boxes(r["abox"], r["ascore"], size) if app else (r["abox"], r["ascore"])
            adets["img"].append(np.full(len(asc), k)); adets["score"].append(asc)
            adets["box"].append(ab)
            gts["img"].append(np.full(len(labels[i]), k)); gts["cls"].append(labels[i].numpy() - 1)
            gts["box"].append(boxes[i].numpy())
        n += len(res)
    cat = lambda d: {k: np.concatenate(v) for k, v in d.items()}
    dets, adets, gts = cat(dets), cat(adets), cat(gts)
    m = coco_map(dets["img"], dets["cls"], dets["score"], dets["box"], gts["img"], gts["cls"], gts["box"])
    ma = coco_map(adets["img"], np.zeros(len(adets["img"]), int), adets["score"], adets["box"],
                  gts["img"], np.zeros(len(gts["img"]), int), gts["box"])
    res = {"map": m["map"], "ap50": m["ap50"], "ap75": m["ap75"], "agnostic_ap50": ma["ap50"],
           "agnostic_map": ma["map"], "genus_top1": top1 / n, "genus_top5": top5 / n, "family_top1": fam1 / n}
    if itop1 or itop5 or ifam1:
        res.update(image_genus_top1=itop1 / n, image_genus_top5=itop5 / n, image_family_top1=ifam1 / n)
    return {**res, "n_images": n}


# ----------------------------------------------------------------------------------------- train
def main() -> None:
    cfg = load("detector")
    tc = cfg["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mnv4_ssdlite")
    ap.add_argument("--boxes", default="manifests/boxes.parquet", help="relative to TRANSFERNER_DATA")
    ap.add_argument("--epochs", type=int, default=tc["epochs"])
    ap.add_argument("--batch", type=int, default=tc["batch"])
    ap.add_argument("--lr", type=float, default=tc["lr"])
    ap.add_argument("--wd", type=float, default=tc.get("weight_decay", 0.05))
    ap.add_argument("--warmup", type=int, default=1000, help="linear warmup steps, then cosine to 0")
    ap.add_argument("--sampler-power", type=float, default=tc.get("sampler_power", 0.5),
                    help="image weight = (train images of its genus)^-p; 0 = uniform, 1 = fully class-balanced")
    ap.add_argument("--fallback", choices=["keep", "drop"], default="keep",
                    help="images where OWLv2 found nothing carry one full-frame box (mostly frame-filling subjects)")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: train images (val/test get a quarter)")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--head", choices=["ssdlite", "shared"], default=cfg["model"].get("head", "ssdlite"),
                    help="ssdlite: torchvision's per-(level, anchor) classifiers; shared: one genus classifier (D-033)")
    ap.add_argument("--backbone-lr-mult", type=float, default=tc.get("backbone_lr_mult", 1.0),
                    help="lr of the pretrained MNv4 layers = lr x this (new extras and head: lr)")
    ap.add_argument("--aux-image", type=float, default=tc.get("aux_image", 0.0),
                    help="weight of the image-level genus loss through the shared classifier (needs --head shared)")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="A/B screens: run only the first N epochs of the full schedule; no test pass, no summary row")
    ap.add_argument("--dw-impl", choices=["shift", "miopen"], default="shift",
                    help="depthwise convs as fused shift-and-add (needs --compile to be fast) or MIOpen's kernels")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke tests: stop each epoch after N steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", default="", help="checkpoint (relative to TRANSFERNER_DATA): score val and test, no training")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    root, dev = data_root(), "cuda"
    size = cfg["model"]["input"]
    genera, family_of, families, splits = load_items(root, args.boxes, args.fallback, args.limit, args.seed)
    print({s: len(v) for s, v in splits.items()}, f"{len(genera)} genera, {len(families)} families", flush=True)
    out_dir = root / "artifacts/detector" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "labels.json").write_text(json.dumps({"genera": genera, "families": families,
                                                     "family_of": family_of.tolist()}))

    train = splits["train"]
    n_g = np.bincount([lab[0] for _, _, lab in train], minlength=len(genera) + 1)
    w = np.array([n_g[lab[0]] for _, _, lab in train], float) ** -args.sampler_power
    sampler = WeightedRandomSampler(torch.as_tensor(w), num_samples=len(train), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    mk = lambda items, train_, **kw: DataLoader(BoxSet(root, items, size, train_), batch_size=args.batch,
                                                num_workers=args.workers, collate_fn=collate, pin_memory=True,
                                                persistent_workers=True, prefetch_factor=4, **kw)
    dl_train = mk(train, True, sampler=sampler, drop_last=True)
    dl_val = mk(splits["val"], False)

    if args.aux_image and args.head != "shared":
        ap.error("--aux-image needs --head shared")
    model = build(len(genera), cfg["model"]["backbone"], size, pretrained=not args.no_pretrained,
                  head=args.head, image_aux=args.aux_image > 0).to(dev)
    n_dw = use_shift_add_depthwise(model) if args.dw_impl == "shift" else 0
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    net = Net(model)
    if args.compile:
        python_headers_for_triton()
        net = torch.compile(net, dynamic=False)
    n_params = sum(p.numel() for p in model.parameters())
    mean = torch.tensor(model.backbone.mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(model.backbone.std, device=dev).view(1, 3, 1, 1)
    groups = {}                                  # (pretrained backbone?, decay?) -> params
    for n, p in model.named_parameters():
        groups.setdefault((n.startswith("backbone.body."), p.ndim > 1), []).append(p)
    opt = torch.optim.AdamW([{"params": ps, "weight_decay": args.wd if dec else 0.0,
                              "lr": args.lr * (args.backbone_lr_mult if pre else 1.0)}
                             for (pre, dec), ps in groups.items()], lr=args.lr)
    steps_per_epoch = min(len(dl_train), args.max_steps or len(dl_train))
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    amp = torch.autocast("cuda", dtype=torch.float16)
    anchors0 = anchors_for(model, size, dev)
    model.train()
    print(f"{n_params / 1e6:.1f}M params, {len(anchors0)} anchors, {steps_per_epoch} steps/epoch, "
          f"{n_dw} depthwise convs as shift-add, compile {args.compile}", flush=True)

    if args.eval_only:
        ck = torch.load(root / args.eval_only, map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        for split in ("val", "test"):
            m = evaluate(model, net, mk(splits[split], False), anchors0, size, family_of, dev, mean, std,
                         args.channels_last, amp)
            print(f"{args.eval_only} (epoch {ck['epoch']}) {split}: " +
                  " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        return

    log = RunLog(f"detector_{args.name}")
    best, best_ep, step = -1.0, -1, 0
    t_start = time.time()
    for ep in range(args.epochs):
        if args.stop_after and ep >= args.stop_after:
            break
        t0, seen, sums = time.time(), 0, torch.zeros(2, device=dev)
        for it, (imgs, boxes, labels, genus) in enumerate(dl_train):
            if it >= steps_per_epoch:
                break
            x = ((imgs.to(dev, non_blocking=True).float() / 255) - mean) / std
            if args.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            targets = [{"boxes": b.to(dev, non_blocking=True), "labels": l.to(dev, non_blocking=True)}
                       for b, l in zip(boxes, labels)]
            with amp:
                out = forward_raw(net, x)
            l_box, l_cls = ssd_loss_batched(model, out, anchors0, targets)
            loss = l_box + l_cls
            if "image_logits" in out:
                l_img = F.cross_entropy(out["image_logits"].float(), genus.to(dev, non_blocking=True) - 1)
                loss = loss + args.aux_image * l_img
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            seen += len(imgs)
            sums += torch.stack([l_box.detach(), l_cls.detach()])
            if it % 200 == 0:
                extra = f" img {l_img.item():.3f}" if "image_logits" in out else ""
                print(f"ep {ep} it {it}/{steps_per_epoch} box {l_box.item():.3f} cls {l_cls.item():.3f}{extra} "
                      f"lr {max(sched.get_last_lr()):.2e} {seen / (time.time() - t0):.0f} img/s", flush=True)
        n_it = it + (it < steps_per_epoch)
        sums = (sums / max(1, n_it)).tolist()
        log.log(ep, "train", loss_box=sums[0], loss_cls=sums[1], img_s=seen / (time.time() - t0))
        torch.save({"model": model.state_dict(), "epoch": ep, "args": vars(args)}, out_dir / "last.pt")
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1 or ep == args.stop_after - 1:
            m = evaluate(model, net, dl_val, anchors0, size, family_of, dev, mean, std, args.channels_last, amp)
            log.log(ep, "val", **m)
            print(f"ep {ep} val " + " ".join(f"{k} {v:.4f}" for k, v in m.items() if k != "n_images") +
                  f" ({time.time() - t0:.0f} s)", flush=True)
            if m["ap50"] > best:
                best, best_ep = m["ap50"], ep
                torch.save({"model": model.state_dict(), "epoch": ep, "args": vars(args), "val": m},
                           out_dir / "best.pt")

    if args.stop_after:                          # A/B screen: selection data only, test stays untouched
        print(f"stopped after {args.stop_after} epochs; best val ap50 {best:.4f} at epoch {best_ep}", flush=True)
        log.close()
        return
    ck = torch.load(out_dir / "best.pt", map_location=dev, weights_only=True)
    model.load_state_dict(ck["model"])
    val = ck["val"]
    test = evaluate(model, net, mk(splits["test"], False), anchors0, size, family_of, dev, mean, std,
                    args.channels_last, amp)
    print(f"best epoch {best_ep}: test " + " ".join(f"{k} {v:.4f}" for k, v in test.items()), flush=True)
    log.log(best_ep, "test", **test)
    log.summary("detector", name=args.name, backbone=cfg["model"]["backbone"], input=size, n_genera=len(genera),
                n_train=len(train), n_val=len(splits["val"]), n_test=len(splits["test"]), epochs=args.epochs,
                best_epoch=best_ep, batch=args.batch, lr=args.lr, wd=args.wd, sampler_power=args.sampler_power,
                fallback=args.fallback, params_m=round(n_params / 1e6, 2), limit=args.limit,
                hours=round((time.time() - t_start) / 3600, 2),
                **{f"val_{k}": round(v, 4) for k, v in val.items() if k != "n_images"},
                **{f"test_{k}": round(v, 4) for k, v in test.items() if k != "n_images"})
    log.close()


if __name__ == "__main__":
    main()
