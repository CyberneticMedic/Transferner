"""Live-label retrain (D-036): the detector's whole-frame genus head, distilled from BioCLIP on every photo.

App feedback (2026-11-23): fast, but the live label needs to be more accurate. The live label is the
detector's whole-frame genus readout (D-033/D-034), trained on only the 100,018 boxed photos (at most 100
per genus). Whole-frame genus needs no boxes, and 1.37M non-specimen training photos have cached BioCLIP
embeddings, so this fine-tunes the D-033 detector (mnv4_shared) with two streams per step:
  boxed     --batch-box photos with OWLv2 boxes: SSD box + class loss (keeps detection) and image CE;
  unboxed   --batch-img photos from all 1.37M: image loss only, (1 - kd) * CE(genus label) +
            kd * CE(BioCLIP genus distribution), the teacher being the production probe (D-030) on the
            cached embeddings, calibrated (T), summed to the detector's genera, top 10 kept.
Half the boxed samples are 2x2 mosaics (--mosaic) so the detector learns several smaller plants per frame, and
a mosaic val metric tracks it. The whole-frame branch becomes MobileNetV4's own classifier head (pool, 960 -> 1280, BN, ReLU, classifier),
initialised from the ImageNet checkpoint's head (--image-head). Both streams add low-light frames
(train_detector.low_light) to the walking-video augmentation. Selection: val whole-frame genus top-1 (all
of val; the regional slice is reported) or the encounter-weighted top-1 (--select), plus --box-weight x the
mosaic box AP50, so a step whose boxes are broken cannot win on the label alone (mnv4_live448 picked step 0,
the 320 px weights at 448: label 0.7648 vs 0.7643 after training, mosaic AP50 0.579 vs 0.675). Test once at
the end. Writes artifacts/detector/<name>/ (best.pt, final.pt) and a row to results/tables/detector_live.csv.
D-046 (user request 2026-11-24: "additional data that has distant plants or plants in a cluttered scene"): two
more boxed sources and two more yardsticks.
  --oi       share of boxed samples that are Open Images plant photos (data/openimages_plants.py): whole-plant
             boxes as class-agnostic positives, group and per-flower boxes as ignore regions, hard negatives
             only where Tree and Plant were both human-verified (else unboxed plants would be taught as background)
  --scene    share of boxed samples drawn from our own real-scene photos: largest box under 10% of the frame,
             boxes covering under 25% of it, or three or more boxes
  --min-ratio  smallest anchor scale (0.2 = 90 px at 448; 0.1 = 45 px)
  scene_ap50   class-agnostic AP50 on the real-scene slice of val/test (ops/mining-20261124 eval_slice_*.parquet)
  oi_ap50      class-agnostic AP50 on Open Images validation photos (hash halves: val / test), detections on
               ignore regions removed; oi_app_ap50 with the app's box rules
A checkpoint with fewer genera (D-045 perennials) starts the new genus rows from the mean of its family's rows.
True negatives (user rule 2026-11-30: plant-free frames are at least 10% of the training images and of the samples):
  --negatives-manifest  the manifest the training plant-free frames and vegetation scenes come from (e.g.
                        manifests/negatives_v2.parquet); the val/test yardsticks always read manifests/negatives.parquet
  --img-negatives P     a share P of the whole-frame stream's samples are plant-free frames, made and scored exactly as
                        the boxed stream's (uniform whole-frame target x --neg-image-weight, no teacher, no box loss)
  --min-negative-share F  abort before training when either share printed at start-up is below F (the rule: 0.10)
Run length: a run is --epochs passes over the whole-frame stream (d046: 3 x 16,817 = 50,451 steps). Plant-free frames
from --img-negatives P take a share P of that stream's samples, so a run of the same length sees (1 - P) of the plant
photos it saw before; to see more, raise --epochs (at P = 0.10, --epochs 4 = 67,268 steps sees 3.6 passes' worth of
plant photos against d046's 3). --max-steps cannot lengthen a run: the loop still stops after --epochs passes (a larger
value only stretches the cosine schedule past the last step), and any --max-steps marks a smoke run (no test split, no
results-table row).
High-resolution photos (user 2026-11-30: train at 576 and 720 px on the higher-resolution photos, keep the photos below
the training resolution, include true negatives):
  --images-hr M   manifests/images_hr.parquet (data/download_hr.py): the real-photo, real-scene, composite and
                  whole-frame streams decode a photo's 1,280 px copy where the manifest's status is 'ok' (identity-
                  checked against the stored copy, so the fractional boxes fit it unchanged) and every other photo
                  from its stored copy (max side 640), so no photo is dropped. Open Images photos, plant-free frames,
                  vegetation scenes and every val/test yardstick keep their stored copies (comparable across runs).
  python -m transferner.train.train_live_head --name mnv4_live
  python -m transferner.train.train_live_head --eval-only artifacts/detector/mnv4_live/best.pt --size 384"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

from ..eval.metrics import coco_map
from ..utils.config import data_root, load
from ..utils.csvlog import RunLog
from .train_detector import (BoxSet, Net, anchors_for, app_boxes, build, collate, detect, evaluate, field_degrade,
                             forward_raw, load_items, nested_whole_boxes, photometric, python_headers_for_triton, ssd_loss_batched,
                             anchor_levels,
                             use_shift_add_depthwise, white_balance)


def teacher(root, out_path, genera, args) -> pd.DataFrame:
    """BioCLIP's calibrated species distribution on every cached training embedding, summed to the
    detector's genera (mass on other genera dropped, then renormalised), top 10. Cached."""
    if out_path.exists():
        z = np.load(out_path, allow_pickle=True)
        return pd.DataFrame({"uuid": z["uuid"], "tidx": list(z["tidx"]), "tp": list(z["tp"])})
    meta = pd.read_parquet(root / args.emb / "train.parquet")
    emb = np.load(root / args.emb / "train.npy", mmap_mode="r")
    sp = pd.read_parquet(root / "manifests/species.parquet").sort_values("class_idx")
    gi = {g: i for i, g in enumerate(genera)}
    G = len(genera)
    s2g = torch.tensor([gi.get(g, G) for g in sp.genus], device="cuda")
    pr = torch.load(root / args.probe, map_location="cuda", weights_only=True)
    W, b, scale = pr["W"].float(), pr["b"].float(), float(pr["scale"])
    T = float((root / args.temperature).read_text())
    idx, prob = [], []
    with torch.no_grad():
        for s in range(0, len(meta), 65536):
            e = torch.from_numpy(np.asarray(emb[s:s + 65536], dtype=np.float32)).cuda()
            p = ((scale * e @ W.T + b) / T).softmax(-1)
            g = torch.zeros(len(e), G + 1, device="cuda").index_add_(1, s2g, p)[:, :G]
            g = g / g.sum(1, keepdim=True).clamp(min=1e-8)
            v, k = g.topk(10, 1)
            idx.append(k.short().cpu().numpy()); prob.append((v / v.sum(1, keepdim=True)).half().cpu().numpy())
    idx, prob = np.concatenate(idx), np.concatenate(prob)
    np.savez(out_path, uuid=meta.uuid.to_numpy(), tidx=idx, tp=prob)
    print(f"teacher: {len(meta):,} photos, top-10 genus mass kept", flush=True)
    return pd.DataFrame({"uuid": meta.uuid.to_numpy(), "tidx": list(idx), "tp": list(prob)})


HR_OK = "ok"                   # data/download_hr.py: the only status whose copy passed the identity check
HR_STREAMS = ("boxed photos", "real scenes", "composite plants", "whole-frame photos")   # main()'s sources that read hr


class HrCopies:
    """--images-hr: {stored path: its high-resolution copy's path}, both relative to the data root, held as two sorted
    fixed-width byte arrays. Every training dataset holds it and the DataLoader workers are forked: a dict of ~430K
    Python strings would be copied into each of the ~24 workers page by page as lookups touch refcounts; these arrays
    are only read. get() is dict.get."""

    def __init__(self, stored, copies):
        keys = np.array([str(p).encode() for p in stored], dtype=bytes)
        vals = np.array([str(p).encode() for p in copies], dtype=bytes)
        assert len(keys) == len(vals) and len(np.unique(keys)) == len(keys), "one copy per stored path"
        o = np.argsort(keys, kind="stable")                   # the order searchsorted compares in
        self.keys, self.vals = keys[o], vals[o]

    def __len__(self):
        return len(self.keys)

    def get(self, path, default=None):
        k = str(path).encode()
        i = int(np.searchsorted(self.keys, k))
        if i < len(self.keys) and self.keys[i] == k:
            return self.vals[i].decode()
        return default


def hr_copies(root, manifest: str):
    """--images-hr -> (HrCopies, the usable rows (path, path_hr, long side), counts). The manifest is data/download_hr
    .py's: one row per uuid; path_hr is relative to the data root and set for status 'ok' only, the copies that passed
    its identity check (aspect ratio within 1% and phash at the stored size within 6 bits of the stored copy's), so the
    fractional boxes fit them unchanged. Any other status (skipped_small: original <= 640 px; rejected_mismatch;
    failed), an 'ok' row without path_hr, a uuid not in images.parquet and a copy missing on disk leave that photo on
    its stored copy."""
    m = pd.read_parquet(root / manifest, columns=["uuid", "path_hr", "status", "w_hr", "h_hr"])
    st = m.status.astype("string")
    status = {str(k): int(v) for k, v in st.fillna("<missing>").value_counts().items()}
    is_ok = (st == HR_OK).fillna(False).to_numpy(bool)
    has = m.path_hr.notna().to_numpy(bool)
    ok = m[is_ok & has].merge(pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"]), on="uuid",
                              how="left")
    no_image = ok.path.isna().to_numpy(bool)
    ok = ok[~no_image]
    on_disk = np.array([(root / str(p)).is_file() for p in ok.path_hr], bool)
    ok = ok[on_disk]
    rows = pd.DataFrame({"path": ok.path.astype(str).to_numpy(), "path_hr": ok.path_hr.astype(str).to_numpy(),
                         "long": np.fmax(pd.to_numeric(ok.w_hr).to_numpy(float, na_value=np.nan),
                                         pd.to_numeric(ok.h_hr).to_numpy(float, na_value=np.nan))})
    info = {"rows": len(m), "status": status, "usable": len(rows), "ok_without_path": int((is_ok & ~has).sum()),
            "not_in_images": int(no_image.sum()), "missing_on_disk": int((~on_disk).sum())}
    return HrCopies(rows.path, rows.path_hr), rows, info


def hr_line(manifest: str, info: dict) -> str:
    st = ", ".join(f"{k} {v:,}" for k, v in sorted(info["status"].items(), key=lambda kv: -kv[1]))
    skip = [f"{info[k]:,} {k.replace('_', ' ')}" for k in ("ok_without_path", "not_in_images", "missing_on_disk") if info[k]]
    return (f"--images-hr {manifest}: {info['usable']:,} usable high-res copies of {info['rows']:,} rows ({st}"
            + (f"; 'ok' rows left on their stored copy: {', '.join(skip)}" if skip else "") + ")")


def hr_usage(rows: pd.DataFrame, streams: dict, size: int, stored_long: pd.Series | None = None) -> str:
    """How many distinct photos of each training stream read a high-res copy, and (with stored_long, {stored path: long
    side}) how many are read at a long side below the training size: kept, as the user asked (2026-11-30)."""
    hr_long = pd.Series(rows["long"].to_numpy(float), index=pd.Index(rows["path"]))
    used, below = [], []
    for k, paths in streams.items():
        idx = pd.Index(pd.unique(np.asarray(paths, dtype=object)))
        use = idx.isin(hr_long.index)
        used.append(f"{k} {int(use.sum()):,} of {len(idx):,}")
        if stored_long is not None:
            long = np.where(use, hr_long.reindex(idx).to_numpy(float), stored_long.reindex(idx).to_numpy(float))
            below.append(f"{k} {int((long < size).sum()):,}")
    return ("high-res copies read: " + ", ".join(used) + "; every other photo reads its stored copy"
            + (f"; read at a long side below the {size} px training size (kept): " + ", ".join(below) if below else ""))


class ImgSet(Dataset):
    """Unboxed photos for the whole-frame loss: random resized crop (walking framing), flip, photometric
    distortion, then the field artefacts incl. low light. hr: as BoxSet's (--images-hr)."""

    def __init__(self, root, paths, labels, tidx, tp, size, low_light_p, photo="ssd", wb_p=0.0, hr=None):
        self.root, self.paths, self.labels, self.tidx, self.tp = root, paths, labels, tidx, tp
        self.size, self.low_light_p, self.wb_p = size, low_light_p, wb_p
        self.hr = hr
        self.tf = v2.Compose([v2.RandomResizedCrop(size, scale=(0.2, 1.0), antialias=True), v2.RandomHorizontalFlip(),
                              photometric(photo)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        img = self.tf(decode_image(str(self.root / (p if self.hr is None else self.hr.get(p, p))), mode=ImageReadMode.RGB))
        if self.wb_p and float(torch.rand(())) < self.wb_p:
            img = white_balance(img)
        img = field_degrade(img, self.size, self.low_light_p)
        return img, int(self.labels[i]), torch.from_numpy(self.tidx[i].astype(np.int64)), torch.from_numpy(self.tp[i].astype(np.float32))


IMG_NEG_LABEL = -1             # whole-frame stream label of a plant-free frame (--img-negatives)


class ImgNegatives(Dataset):
    """--img-negatives: the whole-frame stream with plant-free frames mixed in. Each sample is, with probability p, a
    plant-free frame instead of the sampled photo (as LiveBoxSet's p_neg does for the boxed stream). The frame is made
    exactly as LiveBoxSet.negative makes the boxed stream's (random resized crop 35-100%, flip, photometric, white
    balance, field artefacts) and carries label IMG_NEG_LABEL and an all-zero teacher: whole_frame_loss gives it the
    boxed stream's uniform target at --neg-image-weight and no KD term, and the whole-frame stream has no box loss.
    main() builds it only for p > 0; at p = 0 it draws nothing and returns base[i]."""

    def __init__(self, base: ImgSet, negs, p: float, photo: str = "ssd"):
        self.base, self.negs, self.p = base, negs, p
        self.k = int(np.asarray(base.tidx).shape[1])
        self.bg_tf = v2.Compose([v2.RandomResizedCrop(base.size, scale=(0.35, 1.0), antialias=True), v2.RandomHorizontalFlip(),
                                 photometric(photo)])                       # LiveBoxSet.bg_tf

    def __len__(self):
        return len(self.base)

    def negative(self):
        """LiveBoxSet.negative: _bg(negs) then _finish, the same draws in the same order."""
        p = self.negs[int(torch.randint(0, len(self.negs), ()))]
        img = self.bg_tf(decode_image(str(self.base.root / p), mode=ImageReadMode.RGB))
        if self.base.wb_p and float(torch.rand(())) < self.base.wb_p:
            img = white_balance(img)
        img = field_degrade(img, self.base.size, self.base.low_light_p)
        return img, IMG_NEG_LABEL, torch.zeros(self.k, dtype=torch.int64), torch.zeros(self.k, dtype=torch.float32)

    def __getitem__(self, i):
        if self.p and float(torch.rand(())) < self.p:
            return self.negative()
        return self.base[i]


class MosaicBoxSet(Dataset):
    """Boxed photos, and with probability p a 2x2 mosaic of four of them at half size (YOLO-style): the
    observation photos are close-ups whose box is mostly the whole frame (regional test: median top box 93% of
    the frame), so the live view drew no useful box. Mosaics teach several smaller plants per frame. A mosaic
    has no single genus, so its image label is 0 (ignored by the image loss). With train=False and p=1 it
    builds deterministic mosaics of consecutive photos for the mosaic validation metric. hr: as BoxSet's."""

    def __init__(self, root, items, size, train, p, low_light_p=0.0, seed=0, hr=None):
        self.full = BoxSet(root, items, size, train, low_light_p, hr=hr)
        self.tile = BoxSet(root, items, size // 2, train, low_light_p, hr=hr)
        self.size, self.p, self.train = size, p, train
        self.n = len(items) if train else len(items) // 4

    def __len__(self):
        return len(self.full) if self.train else self.n

    def __getitem__(self, i):
        if self.train and float(torch.rand(())) >= self.p:
            return self.full[i]
        idx = [i] + torch.randint(0, len(self.full), (3,)).tolist() if self.train else [4 * i + k for k in range(4)]
        h = self.size // 2
        img = torch.zeros(3, self.size, self.size, dtype=torch.uint8)
        boxes, labels = [], []
        for k, j in enumerate(idx):
            t, b, lab, _ = self.tile[j]
            oy, ox = (k // 2) * h, (k % 2) * h
            img[:, oy:oy + h, ox:ox + h] = t
            boxes.append(b + torch.tensor([ox, oy, ox, oy], dtype=b.dtype))
            labels.append(lab)
        return img, torch.cat(boxes), torch.cat(labels), 0


K_SOFT = 4


def paste(bg: torch.Tensor, crop: torch.Tensor, x0: int, y0: int, feather: int) -> torch.Tensor:
    """Alpha-blend crop (3, h, w) into bg at (x0, y0) with a linear ramp of `feather` px at the crop's edges,
    so there is no hard seam to learn (audit: hard-seam mosaics were 91% 'detectable' vs 40% feathered)."""
    _, h, w = crop.shape
    f = max(1, min(feather, h // 4, w // 4))
    ry = torch.clamp(torch.minimum(torch.arange(h) + 1, torch.arange(h).flip(0) + 1).float() / f, max=1.0)
    rx = torch.clamp(torch.minimum(torch.arange(w) + 1, torch.arange(w).flip(0) + 1).float() / f, max=1.0)
    a = (ry[:, None] * rx[None, :])[None]
    region = bg[:, y0:y0 + h, x0:x0 + w].float()
    bg[:, y0:y0 + h, x0:x0 + w] = (a * crop.float() + (1 - a) * region).round().clamp(0, 255).byte()
    return bg


class ClutterZoomOut:
    """D-051: RandomZoomOut onto clutter instead of a flat fill. With probability p the photo is shrunk to 1/s of a
    canvas s x its size (s ~ U(1, 3), RandomZoomOut's side_range) and pasted, feathered, at a random place on a real
    vegetation scene (the composites' backgrounds), so no hard rectangular edge marks where the photo is. Its
    targets and ignore boxes move with it."""

    def __init__(self, root, vegs, p: float = 0.3, side=(1.0, 3.0)):
        self.root, self.vegs, self.p, self.side = root, list(vegs), p, side

    def __call__(self, img: torch.Tensor, px: torch.Tensor):
        if not self.vegs or float(torch.rand(())) >= self.p:
            return img, px
        _, h, w = img.shape
        s = float(torch.empty(()).uniform_(*self.side))
        H, W = int(round(h * s)), int(round(w * s))
        if H <= h or W <= w:
            return img, px
        bgp = self.vegs[int(torch.randint(0, len(self.vegs), ()))]
        bg = decode_image(str(self.root / bgp), mode=ImageReadMode.RGB)
        bg = v2.RandomResizedCrop((H, W), scale=(0.35, 1.0), antialias=True)(bg)
        if float(torch.rand(())) < 0.5:
            bg = bg.flip(-1)
        x0, y0 = int(torch.randint(0, W - w + 1, ())), int(torch.randint(0, H - h + 1, ()))
        out = paste(bg.clone(), img, x0, y0, int(torch.randint(4, 17, ())))
        return out, px + torch.tensor([x0, y0, x0, y0], dtype=px.dtype)


PN_MIN_FRAME = 0.3            # D-051 part negatives: whole-plant targets covering at least this share of the view
NO_WHOLE = torch.zeros(0, dtype=torch.bool)


class LiveBoxSet(Dataset):
    """The boxed stream of the D-044 recipe. Each sample is one of:
      a plant-free frame (p_neg; manifests/negatives.parquet): no boxes, so with the SSD loss's negative floor
        the detector learns "no plant here", and a uniform whole-frame target (the presence gate's signal);
      a seam-free composite (p_comp): 1-3 OWLv2-boxed plants cut out with a 10% margin, scaled to 15-50% of the
        frame, feathered and pasted onto a real vegetation scene; boxes where they landed, and an area-weighted
        whole-frame target over the pasted genera (mosaics had none);
      a boxed photo as before, except that vascular full-frame fallback boxes (often wrong; audit
        detector_training-02) contribute no box loss when fallback_off holds the photo's path.
    Returns (img, boxes, labels, soft, (ignore boxes, negatives allowed, whole)) with soft = (genus idx[K_SOFT],
    weight[K_SOFT], uniform, box_loss). whole (D-051 part negatives) is one bool per box, True for a whole-plant
    target covering >= pn_min_frame of the training view on a real-photo stream photo listed in `whole` (the caller
    lists only non-scene photos); it is empty on every other sample (composites, plant-free frames, Open Images,
    the real-scene stream), where the SSD loss keeps today's rule.
    hr (--images-hr; as BoxSet's): the real-photo stream, the real-scene stream and the composites' cut-outs decode a
    listed photo's high-resolution copy; plant-free frames, vegetation scenes and Open Images photos never do.
    comp_negatives=False (D-053): composites mine no hard negatives, so the trees and shrubs of their vegetation
    canvases (distinct distant plants, which the Open Images stream teaches as positives) are not taught as background.
    part, part_ignore (D-053 --part-ignore-below): passed to the real-photo and real-scene BoxSets; a real-scene view
    left with no target mines no hard negatives (its unboxed plants are mostly more of the same flowers and leaves).
    real_zoom (D-053 --real-zoom-out): a ClutterZoomOut for the real-photo stream, which otherwise never zooms out while
    composites are on (finding 7). Its canvas is a plant-free frame by default, so the anchors it adds around the
    shrunken photo are true negatives when mined; with vegetation canvases they would sit on unboxed plants (4c)."""

    def __init__(self, root, items, size, low_light_p, photo, wb_p, p_comp, p_neg, negs, vegs, fallback_off, comp_items,
                 p_oi=0.0, oi_items=(), p_scene=0.0, scene_items=(), ignore=None, scene_zoom_out=True, whole=None,
                 pn_min_frame=PN_MIN_FRAME, scene_zoom_fill="flat", hr=None, comp_negatives=True, real_zoom=None,
                 part=None, part_ignore=0.0):
        self.root, self.items, self.size = root, items, size
        self.comp_negatives = comp_negatives
        self.hr = hr
        self.full = BoxSet(root, items, size, True, low_light_p, photo, zoom_out=p_comp == 0, wb_p=wb_p, ignore=ignore,
                           whole=whole, hr=hr, zoom_fn=real_zoom, part=part, part_ignore=part_ignore)
        self.pn_min_frame = pn_min_frame
        self.p_comp, self.p_neg, self.negs, self.vegs = p_comp, p_neg, negs, vegs
        self.p_oi, self.oi_items, self.p_scene, self.scene_items = p_oi, oi_items, p_scene, scene_items
        zoom_fn = ClutterZoomOut(root, vegs) if scene_zoom_out and scene_zoom_fill == "clutter" else None
        self.scene = (BoxSet(root, list(scene_items), size, True, low_light_p, photo, zoom_out=scene_zoom_out, wb_p=wb_p, ignore=ignore,
                             zoom_fn=zoom_fn, hr=hr, part=part, part_ignore=part_ignore) if p_scene else None)
        self.oi_tf = v2.Compose([photometric(photo), v2.RandomResizedCrop(size, scale=(0.4, 1.0), antialias=True),
                                 v2.RandomHorizontalFlip(), v2.SanitizeBoundingBoxes(min_size=2)])
        self.fallback_off, self.comp_items = fallback_off, comp_items
        self.low_light_p, self.wb_p = low_light_p, wb_p
        self.bg_tf = v2.Compose([v2.RandomResizedCrop(size, scale=(0.35, 1.0), antialias=True), v2.RandomHorizontalFlip(),
                                 photometric(photo)])

    def __len__(self):
        return len(self.items)

    def _soft(self, genera, weights, uniform=False, box_loss=True):
        idx = torch.full((K_SOFT,), 0, dtype=torch.long)
        w = torch.zeros(K_SOFT)
        for k, (g, v) in enumerate(list(zip(genera, weights))[:K_SOFT]):
            idx[k], w[k] = g, v
        if w.sum() > 0:
            w = w / w.sum()
        return idx, w, torch.tensor(uniform), torch.tensor(box_loss)

    def _finish(self, img):
        if self.wb_p and float(torch.rand(())) < self.wb_p:
            img = white_balance(img)
        return field_degrade(img, self.size, self.low_light_p)

    def _bg(self, paths):
        p = paths[int(torch.randint(0, len(paths), ()))]
        return self.bg_tf(decode_image(str(self.root / p), mode=ImageReadMode.RGB))

    def composite(self):
        S = self.size
        img = self._bg(self.vegs).clone()
        boxes, labels, areas = [], [], []
        for _ in range(int(torch.randint(1, 4, ()))):
            path, frac, lab = self.comp_items[int(torch.randint(0, len(self.comp_items), ()))]
            src = decode_image(str(self.root / (path if self.hr is None else self.hr.get(path, path))), mode=ImageReadMode.RGB)
            h, w = src.shape[-2:]
            x0, y0, x1, y1 = (np.asarray(frac[0], np.float32) * np.array([w, h, w, h], np.float32)).tolist()
            mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
            cx0, cy0, cx1, cy1 = max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx) + 1), min(h, int(y1 + my) + 1)
            crop = src[:, cy0:cy1, cx0:cx1]
            if crop.shape[1] < 16 or crop.shape[2] < 16:
                continue
            scale = float(torch.empty(()).uniform_(0.15, 0.5)) * S / max(crop.shape[1:])
            nh, nw = max(8, int(crop.shape[1] * scale)), max(8, int(crop.shape[2] * scale))
            crop = v2.functional.resize(crop, [nh, nw], antialias=True)
            if float(torch.rand(())) < 0.5:
                crop = crop.flip(-1)
            for _try in range(8):                                        # avoid covering earlier pastes
                px, py = int(torch.randint(0, S - nw + 1, ())), int(torch.randint(0, S - nh + 1, ()))
                b = torch.tensor([px + (x0 - cx0) * scale, py + (y0 - cy0) * scale, px + (x1 - cx0) * scale, py + (y1 - cy0) * scale])
                if not boxes or float(box_iou_1(b, torch.stack(boxes)).max()) < 0.2:
                    break
            paste(img, crop, px, py, int(torch.randint(4, 17, ())))
            boxes.append(b.clamp(0, S)); labels.append(int(lab[0])); areas.append(float((b[2] - b[0]) * (b[3] - b[1])))
        img = self._finish(img)
        if not boxes:
            return img, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), self._soft([], [], uniform=False, box_loss=False)
        return img, torch.stack(boxes).float(), torch.tensor(labels), self._soft([l - 1 for l in labels], areas)

    def negative(self):
        img = self._finish(self._bg(self.negs))
        return img, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), self._soft([], [], uniform=True)

    def openimages(self, j=None):
        """An Open Images plant photo: whole-plant boxes as class-agnostic positives (label -1), group and bloom
        boxes, and targets under 6 px, as ignore regions; no whole-frame target (the genus is unknown)."""
        j = int(torch.randint(0, len(self.oi_items), ())) if j is None else j
        path, tgt, ign, neg_ok = self.oi_items[j]
        img = decode_image(str(self.root / path), mode=ImageReadMode.RGB)
        h, w = img.shape[-2:]
        allb = torch.from_numpy(np.concatenate([tgt, ign]).astype(np.float32)) * torch.tensor([w, h, w, h])
        role = torch.tensor([-1] * len(tgt) + [-2] * len(ign))
        img, t = self.oi_tf(tv_tensors.Image(img), {"boxes": tv_tensors.BoundingBoxes(allb, format="XYXY", canvas_size=(h, w)),
                                                    "labels": role})
        b, role = t["boxes"].as_subclass(torch.Tensor).float(), t["labels"]
        tiny = ((b[:, 2] - b[:, 0]) < 6) | ((b[:, 3] - b[:, 1]) < 6)
        role = torch.where(tiny, -2, role)
        img = self._finish(img.as_subclass(torch.Tensor))
        keep = role == -1
        return (img, b[keep], torch.full((int(keep.sum()),), -1, dtype=torch.long),
                self._soft([], [], uniform=False, box_loss=True), (b[~keep], bool(neg_ok), NO_WHOLE))

    def __getitem__(self, i):
        r = float(torch.rand(()))
        none = (torch.zeros(0, 4), True, NO_WHOLE)
        if r < self.p_neg:
            return (*self.negative(), none)
        if r < self.p_neg + self.p_comp:
            return (*self.composite(), none if self.comp_negatives else (none[0], False, NO_WHOLE))
        if r < self.p_neg + self.p_comp + self.p_oi:
            return self.openimages()
        if r < self.p_neg + self.p_comp + self.p_oi + self.p_scene:
            img, b, lab, g, ig = self.scene.sample(int(torch.randint(0, len(self.scene_items), ())))
            neg_ok = not (self.scene.part_ignore > 0 and len(b) == 0)     # --part-ignore-below emptied it: no mining
            return img, b, lab, self._soft([g - 1], [1.0]), (ig, neg_ok, NO_WHOLE)
        img, b, lab, g, ig, wh = self.full.sample_whole(i)
        off = self.items[i][0] in self.fallback_off
        if off:
            b, lab = torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)
        if off or not wh.any():
            wh = NO_WHOLE
        else:                                                   # large in the training view (after the crop)
            wh = wh & ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) >= self.pn_min_frame * self.size * self.size)
        return img, b, lab, self._soft([g - 1], [1.0], box_loss=not off), (ig, True, wh)


def whole_cutouts(items, part: dict) -> list:
    """D-053 --comp-whole-only: composite sources whose cut-out (the item's first box) is a whole plant. Each item
    becomes (path, its first box without a part or ambiguous prompt, that box's label); a photo with only part boxes
    is left out; a photo without prompt flags (candid) keeps its first box."""
    out = []
    for path, frac, lab in items:
        pt = part.get(path)
        if pt is None:
            out.append((path, frac, lab))
            continue
        k = np.flatnonzero(~pt)
        if len(k):
            out.append((path, frac[k[0]:k[0] + 1], lab[k[0]:k[0] + 1]))
    return out


def box_iou_1(b: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    ix = (torch.minimum(b[2], others[:, 2]) - torch.maximum(b[0], others[:, 0])).clamp(min=0)
    iy = (torch.minimum(b[3], others[:, 3]) - torch.maximum(b[1], others[:, 1])).clamp(min=0)
    inter = ix * iy
    area = (b[2] - b[0]) * (b[3] - b[1]) + (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]) - inter
    return inter / area.clamp(min=1e-6)


def collate_live(batch):
    imgs, boxes, labels, soft, extra = zip(*batch)
    idx, w, uni, bl = zip(*soft)
    ign, neg_ok, whole = zip(*extra)
    return (torch.stack(imgs), list(boxes), list(labels), (torch.stack(idx), torch.stack(w), torch.stack(uni), torch.stack(bl)),
            (list(ign), list(neg_ok), list(whole)))


def presence_targets(boxed_free, nbx: int, y: torch.Tensor) -> torch.Tensor:
    """D-053 --presence-head: per sample of a step (the nbx boxed samples first, then the whole-frame stream), 1.0
    when a plant is in the frame and 0.0 for a plant-free frame. boxed_free: the boxed stream's plant-free flags
    (genus[2] of the live recipe; photos, composites, Open Images and scenes all show plants), None = none."""
    b = torch.ones(nbx) if boxed_free is None else 1.0 - boxed_free.float().cpu()
    return torch.cat([b, (y.cpu() != IMG_NEG_LABEL).float()])


def whole_frame_loss(il, nbx: int, genus, y, tidx, tp, kd: float, neg_image_weight: float, live: bool):
    """One step's whole-frame loss -> (l_hard, l_kd, l_img); every tensor on the logits' device. il: the batch's image
    logits, the nbx boxed samples first. Live recipe: genus is the boxed stream's soft target (idx, weight, uniform,
    box_loss): a photo its genus, a composite its pasted genera by area, a plant-free frame (uniform) the uniform
    target -neg_image_weight x mean log p; the whole-frame stream's photos their label (CE) and its plant-free frames
    (label IMG_NEG_LABEL, --img-negatives) the same uniform target; l_hard is the sum over both streams over the
    number of samples with a target. Otherwise genus is the boxed photo's genus label (mosaics 0, ignored). l_kd:
    BioCLIP's distribution on the whole-frame stream's photos, its plant-free frames left out of the mean. With no
    plant-free frame in the whole-frame stream the ops are those of the trainer before --img-negatives."""
    neg = y == IMG_NEG_LABEL
    any_neg = bool(neg.any())
    if live:
        sidx, sw, uni, _ = genus
        lpb = F.log_softmax(il[:nbx], -1)
        per = -(sw * lpb.gather(1, sidx)).sum(1)
        per = torch.where(uni, -neg_image_weight * lpb.mean(1), per)
        has = uni | (sw.sum(1) > 0)
        if any_neg:
            iu, pos = il[nbx:], ~neg
            l_un = (F.cross_entropy(iu[pos], y[pos], reduction="sum")
                    + (-neg_image_weight * F.log_softmax(iu[neg], -1).mean(1)).sum())
        else:
            l_un = F.cross_entropy(il[nbx:], y, reduction="sum")
        l_hard = (per[has].sum() + l_un) / max(1, int(has.sum()) + len(y))
    else:
        if any_neg:
            raise ValueError("plant-free frames in the whole-frame stream need the live recipe's uniform target")
        hard = torch.cat([genus - 1, y])                          # mosaics: genus 0 -> -1, ignored
        l_hard = F.cross_entropy(il, hard, ignore_index=-1)
    logp = F.log_softmax(il[nbx:], -1)
    if any_neg:
        l_kd = -(tp * logp.gather(1, tidx)).sum(1)[~neg].sum() / max(1, int((~neg).sum()))
    else:
        l_kd = -(tp * logp.gather(1, tidx)).sum(1).mean()
    l_img = (1 - kd) * l_hard + kd * l_kd
    return l_hard, l_kd, l_img


def sample_share(p_box: float, batch_box: int, p_img: float, batch_img: int) -> float:
    """Expected share of plant-free frames among one step's samples."""
    return (p_box * batch_box + p_img * batch_img) / (batch_box + batch_img)


def negative_share(sources: dict, plant_free, p_box: float, batch_box: int, p_img: float, batch_img: int) -> dict:
    """The true-negative shares of a training run (user rule 2026-11-30: both at least 10%).
    images: plant-free frames read / distinct images read. sources maps each plant source the streams read (boxed
    photos, composite plants, real scenes, Open Images plants, vegetation scenes, whole-frame photos) to its paths; the
    streams overlap (a boxed photo is also a whole-frame photo), so images are counted once, and a frame that is
    also listed as a plant source is not counted as a negative. samples: sample_share."""
    neg, seen, counts = set(plant_free), set(), {}
    for k, paths in sources.items():
        s = set(paths)
        counts[k] = len(s)
        seen |= s
    n_neg = len(neg - seen)
    n_all = len(seen | neg)
    return {"images": n_neg / max(1, n_all), "samples": sample_share(p_box, batch_box, p_img, batch_img), "n_neg": n_neg,
            "n_all": n_all, "n_plant_free": len(neg), "counts": counts, "p_box": p_box, "batch_box": batch_box, "p_img": p_img,
            "batch_img": batch_img}


def share_line(s: dict) -> str:
    srcs = ", ".join(f"{k} {v:,}" for k, v in s["counts"].items())
    clash = s["n_plant_free"] - s["n_neg"]
    return (f"true negatives: {s['images']:.2%} of training images ({s['n_neg']:,} plant-free train frames / {s['n_all']:,} "
            f"distinct train images read: {srcs}, plant-free {s['n_plant_free']:,}"
            + (f", {clash:,} of them also a plant source, not counted" if clash else "")
            + f"), {s['samples']:.2%} of samples per step (({s['p_box']:g} x {s['batch_box']} + {s['p_img']:g} x "
              f"{s['batch_img']}) / {s['batch_box'] + s['batch_img']})")


SHARE_TOL = 1e-9     # the shares are float ratios: a run exactly at the floor (0.12 x 24 + 0.12 x 64 over 88 computes
                     # 0.11999999999999998) is not short


def frames_needed(floor: float, other: int) -> int:
    """The fewest plant-free train frames k with k / (k + other) >= floor (share_shortfall's test, SHARE_TOL included)."""
    k = max(0, math.ceil(floor * other / (1 - floor) - 1e-6))
    while k / max(1, k + other) < floor - SHARE_TOL:
        k += 1
    return k


def img_negatives_needed(floor: float, p_box: float, batch_box: int, batch_img: int) -> float:
    """The smallest --img-negatives on a 0.0001 grid whose sample_share passes share_shortfall's test at floor (counted
    in whole 0.0001 steps, so the value printed with :g parses back to the same float). >= 1 when none can."""
    k = max(0, math.ceil((floor * (batch_box + batch_img) - p_box * batch_box) / batch_img * 1e4 - 1e-6))
    while k < 10_000 and sample_share(p_box, batch_box, k / 1e4, batch_img) < floor - SHARE_TOL:
        k += 1
    return k / 1e4


def share_shortfall(s: dict, floor: float) -> str:
    """'' when both shares reach floor (within SHARE_TOL), else what falls short and what would reach it; a suggested
    value passes this same test."""
    out = []
    if s["images"] is not None and s["images"] < floor - SHARE_TOL:
        other = s["n_all"] - s["n_neg"]
        out.append(f"plant-free frames are {s['images']:.2%} of the training images; {floor * 100:g}% needs at least "
                   f"{frames_needed(floor, other):,} plant-free train frames beside the {other:,} other images "
                   f"(a larger --negatives-manifest)")
    if s["samples"] < floor - SHARE_TOL:
        p = img_negatives_needed(floor, s["p_box"], s["batch_box"], s["batch_img"])
        fix = (f"needs --img-negatives >= {p:g} at --negatives {s['p_box']:g}" if p < 1 else
               f"is out of reach of --img-negatives (a share below 1) at --negatives {s['p_box']:g}: raise --negatives")
        out.append(f"plant-free frames are {s['samples']:.2%} of the samples per step; {floor * 100:g}% {fix} "
                   f"(batch {s['batch_box']}+{s['batch_img']})")
    return "; ".join(out)


def oi_items(root, split: str) -> list:
    """Open Images plant photos as (path, target boxes, ignore boxes, negatives allowed): OI train -> train; OI
    validation split by a hash of the image id into val and test halves."""
    im = pd.read_parquet(root / "manifests/openimages_plants_images.parquet")
    bx = pd.read_parquet(root / "manifests/openimages_plants.parquet")
    if split == "train":
        im = im[im.oi_split == "train"]
    else:
        half = np.array([int(hashlib.sha1(i.encode()).hexdigest()[:8], 16) % 2 for i in im.image_id])
        im = im[(im.oi_split == "validation").to_numpy() & (half == (0 if split == "val" else 1))]
    im = im[[(root / p).exists() for p in im.path]]
    bx = bx[bx.image_id.isin(set(im.image_id))].sort_values("image_id", kind="stable")
    xy = bx[["x0", "y0", "x1", "y1"]].to_numpy(np.float32)
    tgt = (bx.role == "target").to_numpy()
    ids, start = np.unique(bx.image_id.to_numpy(), return_index=True)
    end = np.append(start[1:], len(bx))
    span = dict(zip(ids, zip(start, end)))
    out = []
    for i, path, ver in zip(im.image_id, im.path, im.verified.fillna("")):
        a, b = span[i]
        both = ("tree_" in ver) and ("plant_" in ver)          # Tree and Plant both human-checked: unboxed = background
        out.append((path, xy[a:b][tgt[a:b]], xy[a:b][~tgt[a:b]], both))
    return out


NEG_EVAL_MANIFEST = "manifests/negatives.parquet"      # the val/test plant-free and composite yardsticks, always


def negative_frames(root, manifest: str = NEG_EVAL_MANIFEST):
    """-> (plant-free train frames, vegetation train scenes, the yardsticks' manifest). The training frames come from
    `manifest` (--negatives-manifest); the val/test yardsticks always read NEG_EVAL_MANIFEST, so runs on a larger
    negatives set stay comparable. A train frame listed in the yardsticks' val or test split, or not on disk, is dropped
    (on NEG_EVAL_MANIFEST itself neither happens: its hash splits are disjoint and every file is present)."""
    negm = pd.read_parquet(root / manifest)
    nege = negm if manifest == NEG_EVAL_MANIFEST else pd.read_parquet(root / NEG_EVAL_MANIFEST)
    held = set(nege.loc[nege.split.isin(["val", "test"]), "path"])
    out = []
    for kind in ("plant_free", "vegetation"):
        p = negm[(negm.kind == kind) & (negm.split == "train")].path.to_numpy()
        leak = np.array([q in held for q in p], bool)
        gone = np.array([not lk and not (root / q).exists() for q, lk in zip(p, leak)], bool)
        if leak.any() or gone.any():
            print(f"{manifest} {kind}: {int(leak.sum()):,} train frames dropped as val/test frames of {NEG_EVAL_MANIFEST}, "
                  f"{int(gone.sum()):,} not on disk; {int((~leak & ~gone).sum()):,} kept", flush=True)
        out.append(p[~leak & ~gone])
    return out[0], out[1], nege


class OIEval(Dataset):
    def __init__(self, root, items, size):
        self.root, self.items, self.size = root, items, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, tgt, ign, _ = self.items[i]
        img = v2.Resize((self.size, self.size), antialias=True)(decode_image(str(self.root / path), mode=ImageReadMode.RGB))
        s = self.size
        return img, torch.from_numpy(tgt * s).float(), torch.from_numpy(ign * s).float(), 0


def oi_eval(model, net, items, size, anchors0, dev, mean, std, workers, dump: dict | None = None, tag: str = "") -> dict:
    """Class-agnostic box AP on Open Images plant photos: real distant and cluttered plants with human boxes.
    A detection half inside an ignore region (group box, flower box) that matches no target at IoU 0.5 is
    dropped, so boxing a hedge or a flower is neither a hit nor a false alarm. Also with the app's box rules.
    With dump, its detections and targets go in dump["<tag>_<raw|app>"] for eval/box_bootstrap.py."""
    from torchvision.ops import box_iou
    model.eval()
    rows = {k: {"img": [], "score": [], "box": []} for k in ("raw", "app")}
    g = {"img": [], "box": []}
    k0 = 0
    dl = DataLoader(OIEval(data_root(), items, size), batch_size=64, num_workers=workers, collate_fn=collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for imgs, tgts, igns, _ in dl:
            out = forward_raw(net, ((imgs.to(dev).float() / 255) - mean) / std)
            res, _ = detect(model.box_coder, {k: v.float() for k, v in out.items()}, anchors0, size)
            for i, r in enumerate(res):
                box, sc = np.asarray(r["abox"], np.float32).reshape(-1, 4), np.asarray(r["ascore"], np.float32)
                if len(box) and len(igns[i]):
                    bt = torch.from_numpy(box)
                    ig = igns[i]
                    ix = (torch.minimum(bt[:, None, 2], ig[:, 2]) - torch.maximum(bt[:, None, 0], ig[:, 0])).clamp(min=0)
                    iy = (torch.minimum(bt[:, None, 3], ig[:, 3]) - torch.maximum(bt[:, None, 1], ig[:, 1])).clamp(min=0)
                    ioa = (ix * iy / ((bt[:, 2] - bt[:, 0]) * (bt[:, 3] - bt[:, 1])).clamp(min=1e-6)[:, None]).amax(1)
                    hit = box_iou(bt, tgts[i]).amax(1) >= 0.5 if len(tgts[i]) else torch.zeros(len(bt), dtype=torch.bool)
                    keep = ((ioa < 0.5) | hit).numpy()
                    box, sc = box[keep], sc[keep]
                for kind, (bb, ss) in (("raw", (box, sc)), ("app", app_boxes(box, sc, size))):
                    rows[kind]["img"].append(np.full(len(ss), k0 + i)); rows[kind]["score"].append(ss); rows[kind]["box"].append(np.asarray(bb).reshape(-1, 4))
                g["img"].append(np.full(len(tgts[i]), k0 + i)); g["box"].append(tgts[i].numpy())
            k0 += len(res)
    model.train()
    gi, gb = np.concatenate(g["img"]), np.concatenate(g["box"])
    out = {}
    for kind, d in rows.items():
        di, ds, db = np.concatenate(d["img"]), np.concatenate(d["score"]), np.concatenate(d["box"])
        m = coco_map(di, np.zeros(len(di), int), ds, db, gi, np.zeros(len(gi), int), gb)
        out["oi_ap50" if kind == "raw" else "oi_app_ap50"] = m["ap50"]
        if dump is not None:
            dump[f"{tag}_{kind}"] = dict(img=di, score=ds, box=db, gt_img=gi, gt_box=gb)
    return out


def scene_flags(items) -> np.ndarray:
    """Real-scene photos among (path, frac boxes, labels) items: largest box under 10% of the frame, boxes
    covering under 25% of it (union on a 64 x 64 grid), or three or more boxes (close to the D-046 mining slice,
    which also counts two whole-plant boxes; items carry no prompts)."""
    out = np.zeros(len(items), bool)
    for k, (_, xy, _) in enumerate(items):
        a = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        if len(xy) >= 3 or a.max() < 0.10:
            out[k] = True
            continue
        grid = np.zeros((64, 64), bool)
        for x0, y0, x1, y1 in (xy * 64).round().astype(int):
            grid[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = True
        out[k] = grid.mean() < 0.25
    return out


CANDID_BOXES, CANDID_IGNORE = "manifests/boxes_candid.parquet", "manifests/boxes_candid_ignore.parquet"
CANDID_PHOTOS = "manifests/candid_photos.parquet"


def candid_items(root, genera: list, boxes_path: str = CANDID_BOXES, ignore_path: str = CANDID_IGNORE,
                 whole: dict | None = None, whole_excl: tuple = (), held_obs: set | None = None,
                 photos_path: str = CANDID_PHOTOS, part: dict | None = None, part_prompts: tuple = ()) -> tuple[list, dict]:
    """D-053 --candid: the candid photos' train targets (data/candid_boxes.py scenes: OWLv2 boxes whose crop ranks the
    observation's genus within 10) as boxed items in load_items' format (path, frac boxes, labels = genus index + 1),
    after drop_nested as the trainer loads its boxes, for the given genera only; their ignore boxes (unconfirmed
    whole-plant boxes, probably neighbours of another genus) as {path: frac boxes}. whole: filled like load_items'.
    held_obs (--clean-split): observations whose photos stay out (the candid split follows splits.parquet, which
    puts 437 candid train observations in boxes_v3's val). part: filled like load_items' (D-053 --part-ignore-below,
    --comp-whole-only)."""
    from ..data.pseudo_boxes import drop_nested
    from ..eval.box_rules import PART_PROMPTS
    gi = {g: i for i, g in enumerate(genera)}
    bx = pd.read_parquet(root / boxes_path)
    bx = bx[(bx.split == "train") & bx.genus.isin(gi)]
    if held_obs is not None:
        ob = pd.read_parquet(root / photos_path, columns=["uuid", "observation_id"]).set_index("uuid").observation_id
        bx = bx[~bx.uuid.map(ob).isin(held_obs).to_numpy()]
    bx = drop_nested(bx).sort_values("uuid", kind="stable").reset_index(drop=True)
    u, start = np.unique(bx.uuid.to_numpy(), return_index=True)
    end = np.append(start[1:], len(bx))
    xy = bx[["x0", "y0", "x1", "y1"]].to_numpy(np.float32)
    lab = (bx.genus.map(gi) + 1).to_numpy()
    path = bx.path.to_numpy()
    items = [(path[s], xy[s:e], lab[s:e]) for s, e in zip(start, end)]
    if whole is not None:
        wh = (bx.prompt.notna() & ~bx.prompt.isin(PART_PROMPTS) & ~bx.prompt.isin(whole_excl)
              & ~bx.fallback.astype(bool)).to_numpy()
        whole.update({path[s]: wh[s:e] for s, e in zip(start, end)})
    if part is not None:
        pt = (bx.prompt.isin(part_prompts) & ~bx.fallback.astype(bool)).to_numpy()
        part.update({path[s]: pt[s:e] for s, e in zip(start, end)})
    ign = {}
    ip = root / ignore_path
    if ip.exists():
        ib = pd.read_parquet(ip)
        ib = ib[ib.split == "train"].merge(bx.drop_duplicates("uuid")[["uuid", "path"]], on="uuid")
        ign = {p: d[["x0", "y0", "x1", "y1"]].to_numpy(np.float32) for p, d in ib.groupby("path", sort=False)}
    return items, ign


def scene_slice(root, items, split) -> list:
    """The real-scene eval slice of a split: the mining's photos (ops/mining-20261124/mine/out/eval_slice_<split>
    .parquet, fixed before D-046) with their boxes from the current manifest."""
    p = root / f"ops/mining-20261124/mine/out/eval_slice_{split}.parquet"
    paths = set(pd.read_parquet(p, columns=["path"]).path) if p.exists() else set()
    return [it for it in items if it[0] in paths]


def remap_genera(state: dict, old: list, new: list, family: dict) -> tuple[dict, int]:
    """Genus-indexed rows (box classifier, whole-frame classifier) of a checkpoint trained on `old` genera, moved
    to `new`; a new genus starts from the mean row of its family's old genera (else of all of them)."""
    oi = {g: i for i, g in enumerate(old)}
    keys = [k for k, v in state.items() if (k.startswith("head.genus.") or k.startswith("head.image_cls.5.")) and v.shape[0] == len(old)]
    fam_rows = {}
    for g, i in oi.items():
        fam_rows.setdefault(family.get(g), []).append(i)
    out = dict(state)
    for k in keys:
        v = state[k]
        rows = []
        for g in new:
            if g in oi:
                rows.append(v[oi[g]])
            else:
                src = fam_rows.get(family.get(g)) or list(range(len(old)))
                rows.append(v[src].mean(0))
        out[k] = torch.stack(rows)
    return out, sum(g not in oi for g in new)


def mosaic_eval(model, net, items, size, anchors0, dev, mean, std, workers, n=2000) -> dict:
    """Class-agnostic box AP on deterministic 2x2 mosaics of the first n val photos: several plants per
    frame, each about a quarter of it, the live walking view the close-up photos lack."""
    model.eval()
    dets, gts = {k: [] for k in ("img", "score", "box")}, {k: [] for k in ("img", "box")}
    k0 = 0
    dl = DataLoader(MosaicBoxSet(data_root(), items[:n], size, False, 1.0), batch_size=64, num_workers=workers, collate_fn=collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for imgs, boxes, _, _ in dl:
            out = forward_raw(net, ((imgs.to(dev).float() / 255) - mean) / std)
            res, _ = detect(model.box_coder, {k: v.float() for k, v in out.items()}, anchors0, size)
            for i, r in enumerate(res):
                dets["img"].append(np.full(len(r["ascore"]), k0 + i)); dets["score"].append(r["ascore"]); dets["box"].append(r["abox"])
                gts["img"].append(np.full(len(boxes[i]), k0 + i)); gts["box"].append(boxes[i].numpy())
            k0 += len(res)
    model.train()
    d = {k: np.concatenate(v) for k, v in dets.items()}
    g = {k: np.concatenate(v) for k, v in gts.items()}
    m = coco_map(d["img"], np.zeros(len(d["img"]), int), d["score"], d["box"], g["img"], np.zeros(len(g["img"]), int), g["box"])
    return {"mosaic_agnostic_ap50": m["ap50"], "mosaic_agnostic_map": m["map"]}


class SeededComposites(Dataset):
    """Deterministic composites (index-seeded) for the composite metric: the walking view of several
    plants on real vegetation without the hard seams the 2x2 mosaic metric rewarded."""

    def __init__(self, base: "LiveBoxSet", n: int):
        self.base, self.n = base, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        torch.manual_seed(100_003 + i)
        img, b, lab, _ = self.base.composite()
        return img, b, lab, 0


class SeededNegatives(Dataset):
    def __init__(self, root, paths, size):
        self.root, self.paths, self.size = root, paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = v2.Resize((self.size, self.size), antialias=True)(decode_image(str(self.root / self.paths[i]), mode=ImageReadMode.RGB))
        return img, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), 0


def composite_eval(model, net, base, size, anchors0, dev, mean, std, workers, n=1500) -> dict:
    """Class-agnostic box AP50 on n seeded composites (see LiveBoxSet.composite)."""
    model.eval()
    dets, gts = {k: [] for k in ("img", "score", "box")}, {k: [] for k in ("img", "box")}
    k0 = 0
    dl = DataLoader(SeededComposites(base, n), batch_size=64, num_workers=workers, collate_fn=collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for imgs, boxes, _, _ in dl:
            out = forward_raw(net, ((imgs.to(dev).float() / 255) - mean) / std)
            res, _ = detect(model.box_coder, {k: v.float() for k, v in out.items()}, anchors0, size)
            for i, r in enumerate(res):
                dets["img"].append(np.full(len(r["ascore"]), k0 + i)); dets["score"].append(r["ascore"]); dets["box"].append(r["abox"])
                gts["img"].append(np.full(len(boxes[i]), k0 + i)); gts["box"].append(boxes[i].numpy())
            k0 += len(res)
    model.train()
    d = {k: np.concatenate(v) for k, v in dets.items()}
    g = {k: np.concatenate(v) for k, v in gts.items()}
    m = coco_map(d["img"], np.zeros(len(d["img"]), int), d["score"], d["box"], g["img"], np.zeros(len(g["img"]), int), g["box"])
    return {"composite_ap50": m["ap50"], "composite_map": m["map"]}


def negative_eval(model, net, root, paths, size, dev, mean, std, workers) -> dict:
    """Plant-free val frames: share with any box at the app's default plant score 0.25, and the median
    top-5 whole-frame mass (the presence gate's signal; lower is better here)."""
    model.eval()
    boxed, masses = [], []
    dl = DataLoader(SeededNegatives(root, paths, size), batch_size=64, num_workers=workers, collate_fn=collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for imgs, _, _, _ in dl:
            out = forward_raw(net, ((imgs.to(dev).float() / 255) - mean) / std)
            obj = 1.0 - out["cls_logits"].float().softmax(-1)[..., 0]
            boxed.append((obj.amax(1) >= 0.25).cpu().numpy())
            masses.append(out["image_logits"].float().softmax(-1).topk(5, 1).values.sum(1).cpu().numpy())
    model.train()
    return {"neg_box_rate": float(np.concatenate(boxed).mean()), "neg_mass_p50": float(np.median(np.concatenate(masses)))}


def trait_items(root, gi, split="val", cap=20, seed=0, emb: str = "artifacts/img_emb",
                held: tuple[set, set] | None = None) -> list:
    """Non-specimen photos (all sources) of genera with cited trait rows, at most `cap` per genus: the guard
    metric for encounter weighting (eval/trait_recall.py; garden edibles and hemlocks are rare in the pool).
    emb, held: as regional_pool."""
    repo = Path(__file__).resolve().parents[3]
    sp = pd.read_parquet(root / "manifests/species.parquet", columns=["class_idx", "scientific_name", "genus"])
    tg = set(sp[sp.scientific_name.isin(set(pd.read_csv(repo / "data/traits/species_traits.csv").scientific_name))].genus)
    m = pd.read_parquet(root / f"{emb}/{split}.parquet", columns=["uuid", "class_idx", "is_specimen"])
    m = drop_held(m, root, held)
    m = m[~m.is_specimen.fillna(False).astype(bool)].merge(sp[["class_idx", "genus"]], on="class_idx")
    m = m[m.genus.isin(tg) & m.genus.isin(gi)].merge(pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"]), on="uuid")
    m = m.sample(frac=1, random_state=seed).groupby("genus").head(cap)
    box = np.zeros((1, 4), np.float32)
    return [(p, box, np.array([gi[g] + 1])) for p, g in zip(m.path, m.genus)]


def trait_eval(model, net, items, size, n_genera, dev, mean, std, workers) -> dict:
    model.eval()
    hit = np.zeros(n_genera); cnt = np.zeros(n_genera)
    dl = DataLoader(BoxSet(data_root(), items, size, False), batch_size=128, num_workers=workers, collate_fn=collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for imgs, _, _, genus in dl:
            p = forward_raw(net, ((imgs.to(dev).float() / 255) - mean) / std)["image_logits"].argmax(1).cpu().numpy()
            y = genus.numpy() - 1
            np.add.at(cnt, y, 1); np.add.at(hit, y, p == y)
    model.train()
    m = cnt > 0
    return {"trait_genus_recall": float((hit[m] / cnt[m]).mean())}


def encounter_share(root, genera) -> np.ndarray:
    """Each detector genus' share of the 2.27M regional GBIF observations (priors_state_month, all states/months)."""
    sp = pd.read_parquet(root / "manifests/species.parquet", columns=["gbif_taxon_key", "genus"])
    pr = pd.read_parquet(root / "manifests/priors_state_month.parquet").merge(sp, on="gbif_taxon_key")
    c = pr.groupby("genus")["count"].sum().reindex(genera).fillna(0).to_numpy(float) + 1.0
    return c / c.sum()


def box_split_observations(root, boxes_path: str, splits: tuple) -> tuple[set, set]:
    """D-053 --clean-split: the uuids of the box manifest's photos in `splits` and their observation ids. boxes_v3
    keeps the split of its build; the D-045 re-split (splits.parquet, img_emb_v2) moved 19,839 of its val photos
    into img_emb_v2's train and 19,821 of its train photos into img_emb_v2's val (test is identical in both)."""
    img = pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "observation_id"])
    bx = pd.read_parquet(root / boxes_path, columns=["uuid", "split"]).drop_duplicates("uuid")
    h = bx[bx.split.isin(splits)].merge(img, on="uuid", how="left")
    return set(h.uuid), set(h.observation_id.dropna())


def drop_held(m: pd.DataFrame, root, held: tuple[set, set] | None) -> pd.DataFrame:
    """Rows of m (uuid column) whose photo or observation is not in held = (uuids, observation ids)."""
    if held is None:
        return m
    obs = pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "observation_id"])
    o = m[["uuid"]].merge(obs, on="uuid", how="left").observation_id.to_numpy()
    return m[~(m.uuid.isin(held[0]).to_numpy() | pd.Series(o).isin(held[1]).to_numpy())]


def regional_pool(root, split, gi, emb: str = "artifacts/img_emb", held: tuple[set, set] | None = None) -> list:
    """BioCLIP's regional photos of a split (non-specimen, genus known to the detector) as BoxSet items with a
    dummy box: ~20K val photos, far more per common genus than the detector's capped boxed split. held: photos and
    observations to leave out (--clean-split: the box manifest's train; emb: the image stream's embedding set)."""
    m = pd.read_parquet(root / f"{emb}/{split}.parquet", columns=["uuid", "class_idx", "is_specimen", "source"])
    m = m[(m.source == "gbif_regional") & ~m.is_specimen.fillna(False).astype(bool)]
    m = drop_held(m, root, held)
    sp = pd.read_parquet(root / "manifests/species.parquet", columns=["class_idx", "genus"])
    paths = pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"])
    m = m.merge(sp, on="class_idx").merge(paths, on="uuid")
    m = m[m.genus.isin(gi)]
    box = np.zeros((1, 4), np.float32)
    return [(p, box, np.array([gi[g] + 1])) for p, g in zip(m.path, m.genus)]


def encounter_eval(model, net, items, size, enc, dev, mean, std, workers) -> dict:
    """Whole-frame genus recall per genus on regional photos, averaged with each genus weighted by how often it
    is met (D-040): the live accuracy to expect on a walk, not on a per-species-capped photo set."""
    model.eval()
    hit = np.zeros(len(enc)); cnt = np.zeros(len(enc))
    dl = DataLoader(BoxSet(data_root(), items, size, False), batch_size=128, num_workers=workers, collate_fn=collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for imgs, _, _, genus in dl:
            p = forward_raw(net, ((imgs.to(dev).float() / 255) - mean) / std)["image_logits"].argmax(1).cpu().numpy()
            y = genus.numpy() - 1
            np.add.at(cnt, y, 1); np.add.at(hit, y, p == y)
    model.train()
    m = cnt > 0
    rec = hit[m] / cnt[m]
    top50 = np.argsort(-enc)[:50]
    m50 = np.zeros(len(enc), bool); m50[top50] = True
    return {"encounter_top1": float((rec * enc[m]).sum() / enc[m].sum()), "pool_top1": float(hit.sum() / cnt.sum()),
            "top50_recall": float((hit[m50 & m].sum()) / max(cnt[m50 & m].sum(), 1)), "pool_n": int(cnt.sum())}


def pool_kwargs(root, args) -> dict:
    """regional_pool / trait_items arguments: today's (img_emb v1's split) or, with --clean-split, --emb's split
    without the box manifest's train photos and observations."""
    return dict(emb=args.emb, held=box_split_observations(root, args.boxes, ("train",))) if args.clean_split else {}


def eval_only(root, args, init, genera, family_of, splits, size, gi, dev) -> None:
    """Val and test metrics of a trained live checkpoint at --size (resolution sweeps without retraining)."""
    pk = pool_kwargs(root, args)
    model = build(len(genera), load("detector")["model"]["backbone"], size, pretrained=False, head="shared", image_aux=True,
                  image_head=args.image_head, min_ratio=init["args"].get("min_ratio", 0.2))
    missing, _ = model.load_state_dict(init["model"], strict=False)
    assert not missing, f"checkpoint lacks {sorted(missing)[:4]}"
    model.to(dev)
    use_shift_add_depthwise(model)
    python_headers_for_triton()
    net = torch.compile(Net(model), dynamic=False)
    mean = torch.tensor(model.backbone.mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(model.backbone.std, device=dev).view(1, 3, 1, 1)
    anchors0 = anchors_for(model, size, dev)
    enc = encounter_share(root, genera)
    im = pd.read_parquet(root / "manifests/images.parquet", columns=["path", "source"]).set_index("path").source
    w = args.workers_img
    # the D-044 yardsticks (seeded composites, plant-free frames, toxic genera), built exactly as main() builds them
    bx = pd.read_parquet(root / args.boxes, columns=["uuid", "fallback"]).merge(
        pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"]), on="uuid")
    fb_paths = set(bx[bx.fallback].path)
    negm = pd.read_parquet(root / NEG_EVAL_MANIFEST)
    amp = torch.autocast("cuda", dtype=torch.float16)
    for split in ("val", "test"):                                 # D-046 yardsticks: real scenes, Open Images plants
        sc = [it for it in scene_slice(root, splits[split], split) if it[0] not in fb_paths]
        row = {}
        for tag, app in (("scene", False), ("scene_app", True)):
            det = evaluate(model, net, DataLoader(BoxSet(root, sc, size, False), batch_size=64, num_workers=w, collate_fn=collate),
                           anchors0, size, family_of, dev, mean, std, False, amp, app)
            row[f"{tag}_ap50"] = det["agnostic_ap50"]
        row.update(oi_eval(model, net, oi_items(root, split), size, anchors0, dev, mean, std, w))
        print(f"d046 {args.eval_only} @ {size} {split} scene n {len(sc):,} " + " ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)
    if args.boxes_only:
        # test box AP on every photo, and on photos with real boxes only: the D-044 recipe drops the box loss on
        # vascular full-frame fallback boxes (19% of boxed photos), which the all-photo AP still scores as targets
        real = [it for it in splits["test"] if it[0] not in fb_paths]
        for tag, items, app in (("all", splits["test"], False), ("real_boxes", real, False), ("real_boxes app_rules", real, True)):
            det = evaluate(model, net, DataLoader(BoxSet(root, items, size, False), batch_size=64, num_workers=w, collate_fn=collate),
                           anchors0, size, family_of, dev, mean, std, False, amp, app)
            print(f"boxes-only {args.eval_only} @ {size} test {tag} n {len(items):,} agnostic_ap50 {det['agnostic_ap50']:.4f} "
                  f"agnostic_map {det['agnostic_map']:.4f} ap50 {det['ap50']:.4f}", flush=True)
        if args.ignore_boxes:
            # D-049: the box check's rejects as ignore regions at test time too (oi_eval's rule: a detection at least
            # half inside one that matches no target at IoU 0.5 is dropped). Without them a model that is no longer
            # taught to call those plants background is charged a false alarm for each one it finds.
            ib = pd.read_parquet(root / args.ignore_boxes, columns=["uuid", "x0", "y0", "x1", "y1"]).merge(
                pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"]), on="uuid")
            ign = {p: d[["x0", "y0", "x1", "y1"]].to_numpy(np.float32) for p, d in ib.groupby("path", sort=False)}
            none = np.zeros((0, 4), np.float32)
            sc = {it[0] for it in scene_slice(root, splits["test"], "test")}
            dets = {}
            for tag, items in (("real_boxes", real), ("scene", [it for it in real if it[0] in sc])):
                n_ig = sum(len(ign.get(it[0], none)) for it in items)
                for mode, use in (("no ignore", False), ("ignore", True)):
                    oi = [(p, frac, ign.get(p, none) if use else none, False) for p, frac, _ in items]
                    r = oi_eval(model, net, oi, size, anchors0, dev, mean, std, w, dets, f"{tag}_{mode.replace(' ', '_')}")
                    print(f"boxes-only {args.eval_only} @ {size} test {tag} {mode} n {len(items):,} ignore boxes "
                          f"{n_ig if use else 0:,} agnostic_ap50 {r['oi_ap50']:.4f} app_rules {r['oi_app_ap50']:.4f}", flush=True)
            if args.dump_dets:
                np.savez_compressed(root / args.dump_dets, **{f"{k}__{f}": v for k, d in dets.items() for f, v in d.items()})
                print(f"boxes-only detections -> {args.dump_dets} ({', '.join(dets)})", flush=True)
        return
    for split in ("val", "test"):
        m = image_eval(model, net, splits[split], size, family_of, dev, mean, std, w)
        r = image_eval(model, net, [x for x in splits[split] if im.get(x[0]) == "gbif_regional"], size, family_of, dev, mean, std, w)
        negs = negm[(negm.kind == "plant_free") & (negm.split == split)].sample(1500, random_state=0).path.to_numpy()
        items = [it for it in splits[split] if it[0] not in fb_paths]
        comp = LiveBoxSet(root, items, size, 0.0, "jitter", 0.0, 1.0, 0.0, negs,
                          negm[(negm.kind == "vegetation") & (negm.split == split)].path.to_numpy(), set(), items)
        row = {**{k: v for k, v in m.items() if k != "n"}, **{f"regional_{k}": v for k, v in r.items() if k != "n"},
               **mosaic_eval(model, net, splits[split], size, anchors0, dev, mean, std, w),
               **encounter_eval(model, net, regional_pool(root, split, gi, **pk), size, enc, dev, mean, std, w),
               **composite_eval(model, net, comp, size, anchors0, dev, mean, std, w),
               **negative_eval(model, net, root, negs, size, dev, mean, std, w),
               **trait_eval(model, net, trait_items(root, gi, split, **pk), size, len(genera), dev, mean, std, w)}
        print(f"eval-only {args.eval_only} @ {size} {split} " + " ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)


def image_eval(model, net, items, size, family_of, dev, mean, std, workers) -> dict:
    """Whole-frame genus top-1/top-5 and family top-1 on a list of (path, boxes, labels) items."""
    fam = torch.as_tensor(family_of, device=dev)
    n_fam = int(family_of.max()) + 1
    t1 = t5 = f1 = n = 0
    model.eval()
    dl = DataLoader(BoxSet(data_root(), items, size, False), batch_size=128, num_workers=workers, collate_fn=collate)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for imgs, _, _, genus in dl:
            x = ((imgs.to(dev).float() / 255) - mean) / std
            p = forward_raw(net, x)["image_logits"].float().softmax(-1)
            y = genus.to(dev) - 1
            t1 += int((p.argmax(1) == y).sum()); t5 += int((p.topk(5, 1).indices == y[:, None]).any(1).sum())
            f1 += int((torch.zeros(len(y), n_fam, device=dev).index_add_(1, fam, p).argmax(1) == fam[y]).sum())
            n += len(y)
    model.train()
    return {"image_genus_top1": t1 / n, "image_genus_top5": t5 / n, "image_family_top1": f1 / n, "n": n}


def main() -> None:
    cfg = load("detector")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mnv4_live")
    ap.add_argument("--init", default="artifacts/detector/mnv4_shared/best.pt")
    ap.add_argument("--boxes", default="manifests/boxes.parquet")
    ap.add_argument("--image-head", type=int, default=1280)
    ap.add_argument("--size", type=int, default=0, help="input size (default: configs/detector.yaml model.input, 320)")
    ap.add_argument("--epochs", type=int, default=3, help="passes over the unboxed photos")
    ap.add_argument("--batch-box", type=int, default=32)
    ap.add_argument("--batch-img", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3, help="new whole-frame head; old heads x0.3, backbone x --backbone-lr-mult")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--kd", type=float, default=0.5, help="weight of the BioCLIP soft target in the image loss")
    ap.add_argument("--img-weight", type=float, default=1.0)
    ap.add_argument("--low-light", type=float, default=0.2)
    ap.add_argument("--mosaic", type=float, default=0.5, help="share of boxed samples that are 2x2 mosaics")
    ap.add_argument("--sampler-power", type=float, default=0.5)
    ap.add_argument("--encounter-mix", type=float, default=0.0,
                    help="unboxed sampler: share of each genus' training attention set by how often it is met in the region "
                         "(its share of regional observations ^ --encounter-power); the rest stays n^sampler-power (D-040)")
    ap.add_argument("--encounter-power", type=float, default=1.0)
    ap.add_argument("--select", choices=["val", "encounter", "pool"], default="val",
                    help="checkpoint selection: val whole-frame genus top-1, or encounter-weighted regional val top-1")
    ap.add_argument("--box-weight", type=float, default=0.25, help="selection: + this x val mosaic (or composite) agnostic AP50")
    ap.add_argument("--preset", choices=["", "d044", "d046"], default="",
                    help="d044: composites 0.4, plant-free frames 0.15, negative floor 32, no negatives inside boxes, "
                         "vascular fallback boxes out of the box loss, colour jitter without channel shuffles + white "
                         "balance 0.3, no mosaics, encounter weighting with trait genera exempt, select on pool top-1; "
                         "d046: d044 with composites 0.25, Open Images plants 0.15, real scenes 0.15, anchors from 0.1, "
                         "boxes selected on the mean of composite, scene and Open Images AP50")
    # default None, not 0: --preset d046 fills these only when they are not given, so "--scene 0" turns scenes off (D-051)
    ap.add_argument("--oi", type=float, default=None, help="share of boxed samples that are Open Images plant photos (D-046)")
    ap.add_argument("--presence-head", type=float, default=0.0, help="D-053 (0 = off): weight of a plant-presence "
                    "logit's loss (BCE: 1 for every plant sample of both streams, 0 for plant-free frames); the logit is "
                    "one more 1x1 conv on the whole-frame head's hidden layer (output 'presence_logit')")
    ap.add_argument("--clean-split", action="store_true", help="D-053: keep the box manifest's val/test photos and "
                    "their observations out of the whole-frame stream and the candid photos (boxes_v3 keeps its build's "
                    "split; img_emb_v2's train holds 19,839 of its val photos), and score the regional pool and trait "
                    "sets on --emb's split without the box manifest's train observations")
    ap.add_argument("--candid", action="store_true", help="D-053: add the candid photos' train targets "
                    "(manifests/boxes_candid.parquet, data/candid_boxes.py scenes) to the boxed real-photo stream, with "
                    "their ignore boxes; the scene-like ones reach the real-scene stream through scene_flags")
    ap.add_argument("--scene", type=float, default=None, help="share of boxed samples that are real-scene photos (D-046)")
    ap.add_argument("--scene-zoom-fill", choices=["flat", "clutter"], default="flat", help="real-scene zoom-out canvas: "
                    "flat grey (D-046) or a real vegetation scene with the photo feathered in (D-051, ClutterZoomOut)")
    ap.add_argument("--pn-nested-ignore", action="store_true", help="with --part-negatives: the whole-plant boxes "
                    "drop_nested removes on those photos become ignore regions (D-051 variant V1)")
    ap.add_argument("--pn-unflag", default="", help="with --part-negatives: comma-separated OWLv2 prompts not flagged as "
                    "whole plants, e.g. 'a wildflower' (D-051 variant V2)")
    ap.add_argument("--real-zoom-out", type=float, default=0.0, help="D-053: probability that a real-photo stream sample is "
                    "zoomed out (ClutterZoomOut: shrunk to 1/s, s ~ U(1, --real-zoom-side), and feathered onto a canvas); "
                    "0 = off, the stream as before (it never zooms out while composites are on)")
    ap.add_argument("--real-zoom-side", type=float, default=3.0, help="largest zoom-out factor s for --real-zoom-out")
    ap.add_argument("--real-zoom-fill", choices=["plant-free", "vegetation"], default="plant-free",
                    help="--real-zoom-out canvas: plant-free frames (their anchors are true negatives) or vegetation scenes")
    ap.add_argument("--no-scene-zoom-out", action="store_true", help="real-scene stream without RandomZoomOut (D-051 "
                    "ablation: zoom-out pastes the photo with hard edges on a flat fill, where only the small plants are targets)")
    ap.add_argument("--ignore-boxes", default="", help="boxes ignored by the SSD loss on train photos, e.g. "
                    "manifests/boxes_v3_ignore.parquet (D-046b: the box check's rejects on photos that keep other boxes)")
    ap.add_argument("--min-ratio", type=float, default=None, help="smallest anchor scale (default: the init checkpoint's, else 0.2)")
    ap.add_argument("--select-boxes", choices=["composite", "mean"], default="composite",
                    help="selection box term: composite AP50, or the mean of composite, scene and Open Images AP50")
    ap.add_argument("--eval-genera", default="", help="with --eval-only: a labels.json; score only photos of its genera")
    ap.add_argument("--composite", type=float, default=0.0, help="share of boxed samples that are seam-free composites")
    ap.add_argument("--negatives", type=float, default=0.0, help="share of boxed samples that are plant-free frames")
    ap.add_argument("--negatives-manifest", default=NEG_EVAL_MANIFEST, help="manifest of the training plant-free frames "
                    "and vegetation scenes, both streams (e.g. manifests/negatives_v2.parquet); the val/test yardsticks "
                    f"always read {NEG_EVAL_MANIFEST}")
    ap.add_argument("--img-negatives", type=float, default=0.0, help="share of the whole-frame stream's samples that are "
                    "plant-free frames (0 = off), made and scored as the boxed stream's: uniform target x --neg-image-weight, "
                    "no teacher, no box loss")
    ap.add_argument("--min-negative-share", type=float, default=0.0, help="abort before training when plant-free frames are "
                    "below this share of the training images or of the samples per step (0 = no check; user rule "
                    "2026-11-30: 0.10 for every live retrain)")
    ap.add_argument("--images-hr", default="", help="manifest of high-resolution copies of the boxed photos (e.g. "
                    "manifests/images_hr.parquet, data/download_hr.py; '' = off): the real-photo, real-scene, composite and "
                    "whole-frame streams decode a photo's copy where its status is 'ok' (fractional boxes unchanged) and "
                    "every other photo from its stored copy, so none is dropped; Open Images, plant-free frames, "
                    "vegetation scenes and the val/test yardsticks keep their stored copies")
    ap.add_argument("--neg-floor", type=int, default=0, help="SSD loss: at least this many hard negatives per image")
    ap.add_argument("--inside-ignore", type=float, default=0.0, help="SSD loss: no negatives this much inside a GT box")
    ap.add_argument("--part-negatives", type=float, default=0.0, help="D-051 (0 = off): inside a whole-plant target "
                    f"(not a part prompt) covering >= {PN_MIN_FRAME * 100:.0f}%% of the view, on non-scene real-stream photos, an "
                    "anchor smaller than this x the target's area may be mined as a negative despite --inside-ignore")
    ap.add_argument("--mine-protect", type=float, default=0.0, help="D-053 (0 = off): SSD loss: an anchor with IoU >= this "
                    "against a GT, or holding >= half of a GT, is never a hard negative (small plants' neighbouring anchors)")
    ap.add_argument("--mine-protect-px", type=float, default=0.0, help="D-053 (0 = off, the m1-m4 arms): --mine-protect "
                    "only around GTs smaller than this (sqrt of area, px), and only anchors up to 16 x the GT's area; "
                    "without it the whole-frame anchor and large plants' enclosing anchors are protected too")
    ap.add_argument("--neg-floor-empty-only", action="store_true", help="D-053: --neg-floor only on images without a "
                    "positive (plant-free frames); images with plants mine 3 x their positives")
    ap.add_argument("--assign", choices=["iou", "atss", "atss_small", "atss_oi"], default="iou", help="D-053: SSD anchor assignment: "
                    "IoU >= 0.5 (today), ATSS (adaptive per-GT IoU threshold over the 9 nearest anchors per level; small "
                    "plants get more than their one forced anchor, large ones half their positives), or atss_small (IoU >= "
                    "0.5 for every plant, plus ATSS positives for plants under --atss-max-px), or atss_oi (atss_small for the Open "
                    "Images stream's human boxes only; the OWLv2 boxes that small are mostly flowers and leaves)")
    ap.add_argument("--atss-max-px", type=float, default=64.0, help="D-053: --assign atss_small/atss_oi adds ATSS positives to "
                    "plants with sqrt(box area) under this many pixels of the training frame (64 at 448 = 2%% of the frame)")
    ap.add_argument("--part-ignore-below", type=float, default=0.0, help="D-053 (0 = off): on the real-photo and real-"
                    "scene streams, an OWLv2 box with a part or ambiguous prompt (a leaf, a flower, a fruit, a tree trunk, "
                    "a wildflower) covering under this share of the training view after the crop is an ignore region, "
                    "neither positive nor negative. Training otherwise keeps every part box that is not 90%% inside a "
                    "larger one as a plant (60%% of the train boxes; 90%% of those under 25%% of the photo), and most "
                    "false boxes are pieces of the photographed plant")
    ap.add_argument("--comp-whole-only", action="store_true", help="D-053: composites cut out only boxes without a part "
                    "or ambiguous prompt (55%% of today's cut-outs are a leaf, flower, fruit, trunk or wildflower box, "
                    "pasted as a plant at 15-50%% of the frame's side)")
    ap.add_argument("--no-comp-negatives", action="store_true", help="D-053: composites mine no hard negatives (the "
                    "trees and shrubs of their vegetation canvases are not taught as background)")
    ap.add_argument("--fallback-box-loss", choices=["keep", "vascular_off"], default="keep")
    ap.add_argument("--photo", choices=["ssd", "jitter"], default="ssd")
    ap.add_argument("--wb", type=float, default=0.0, help="white-balance augmentation probability")
    ap.add_argument("--neg-image-weight", type=float, default=0.5, help="weight of the uniform whole-frame target on plant-free frames")
    ap.add_argument("--neg-weight", type=float, default=0.25, help="selection: - this x plant-free frames with a box")
    ap.add_argument("--encounter-exempt-traits", action="store_true", help="genera with cited trait rows keep at least their balanced share")
    ap.add_argument("--eval-only", default="", help="checkpoint: val + test metrics at --size, no training, no table row")
    ap.add_argument("--boxes-only", action="store_true", help="with --eval-only: test box AP on all photos and on real-box photos")
    ap.add_argument("--dump-dets", default="", help="with --boxes-only and --ignore-boxes: save the real-photo and scene "
                    "detections (npz under the data root) for python -m transferner.eval.box_bootstrap")
    ap.add_argument("--emb", default="artifacts/img_emb", help="BioCLIP embedding set for the unboxed stream and teacher (D-045: img_emb_v2)")
    ap.add_argument("--probe", default="artifacts/probe.pt", help="teacher probe")
    ap.add_argument("--temperature", default="artifacts/temperature.txt")
    ap.add_argument("--eval-every", type=int, default=4000, help="steps")
    ap.add_argument("--workers-img", type=int, default=14)
    ap.add_argument("--workers-box", type=int, default=6)
    ap.add_argument("--limit-img", type=int, default=0, help="smoke tests: unboxed photos")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke tests: total steps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.preset == "d044":
        for k, v in dict(composite=0.4, negatives=0.15, neg_floor=32, inside_ignore=0.5, fallback_box_loss="vascular_off",
                         photo="jitter", wb=0.3, mosaic=0.0, encounter_exempt_traits=True, select="pool").items():
            setattr(args, k, v)
    if args.preset == "d046":
        for k, v in dict(composite=0.25, negatives=0.15, neg_floor=32, inside_ignore=0.5, fallback_box_loss="vascular_off",
                         photo="jitter", wb=0.3, mosaic=0.0, encounter_exempt_traits=True, select="pool", select_boxes="mean").items():
            setattr(args, k, v)
        for k, v in dict(oi=0.15, scene=0.15, min_ratio=0.1).items():      # these three can be overridden, also by 0
            if getattr(args, k) is None:
                setattr(args, k, v)
    for k in ("oi", "scene"):
        if getattr(args, k) is None:
            setattr(args, k, 0.0)
    live = bool(args.composite or args.negatives or args.fallback_box_loss != "keep" or args.photo != "ssd")
    if args.eval_only and args.images_hr:
        ap.error("--images-hr is for the training streams; --eval-only scores the stored copies, as every yardstick does")
    if not args.eval_only:
        if args.img_negatives and not live:
            ap.error("--img-negatives needs the live recipe (a --preset, --negatives or --composite): its uniform target")
        if not 0.0 <= args.img_negatives < 1.0:
            ap.error("--img-negatives is a share in [0, 1)")
        if args.real_zoom_out and not live:
            ap.error("--real-zoom-out needs the live recipe (a --preset, --negatives or --composite): LiveBoxSet's stream")
        if not 0.0 <= args.real_zoom_out <= 1.0 or args.real_zoom_side <= 1.0:
            ap.error("--real-zoom-out is a probability in [0, 1] and --real-zoom-side a factor above 1")
        if not 0.0 <= args.min_negative_share < 1.0:
            ap.error("--min-negative-share is a share in [0, 1)")
        if args.images_hr and not (data_root() / args.images_hr).is_file():
            ap.error(f"--images-hr: no {data_root() / args.images_hr}")
        short = share_shortfall({"images": None, "samples": sample_share(args.negatives, args.batch_box, args.img_negatives,
                                 args.batch_img), "p_box": args.negatives, "batch_box": args.batch_box,
                                 "batch_img": args.batch_img}, args.min_negative_share) if args.min_negative_share else ""
        if short:                                                   # before any data is read
            raise SystemExit(f"--min-negative-share {args.min_negative_share:g}: {short}; not training")
    torch.manual_seed(args.seed)
    # every eval set's last partial batch is a new shape; at torch's default of 8 recompiles the train step itself
    # (train-mode BN) fell back to eager and ran out of memory (D-046 smoke test with the scene and OI yardsticks)
    torch._dynamo.config.recompile_limit = 64
    root, dev = data_root(), "cuda"
    size = args.size or cfg["model"]["input"]
    args.size = size
    if args.eval_only:
        args.init = args.eval_only
    init = torch.load(root / args.init, map_location="cpu", weights_only=True)
    init_labels = root / Path(args.init).parent / "labels.json"
    init_genera = json.loads(init_labels.read_text())["genera"] if init_labels.exists() else None
    whole_all = {} if args.part_negatives > 0 and not args.eval_only else None      # {path: whole-plant flag per box}
    part_all = ({} if (args.part_ignore_below > 0 or args.comp_whole_only) and not args.eval_only
                else None)                                                        # {path: part-prompt flag per box}
    from ..eval.box_rules import AMBIGUOUS_PROMPTS, PART_PROMPTS
    genera, family_of, families, splits = load_items(root, args.boxes, init["args"].get("fallback", "keep"), 0, args.seed,
                                                     genera=init_genera if args.eval_only else None, whole=whole_all,
                                                     whole_excl=tuple(x.strip() for x in args.pn_unflag.split(",") if x.strip()),
                                                     part=part_all, part_prompts=PART_PROMPTS + AMBIGUOUS_PROMPTS)
    if part_all is not None and args.part_ignore_below > 0:
        n_pt = sum(int(v.sum()) for v in part_all.values()); n_all = sum(len(v) for v in part_all.values())
        print(f"D-053 part ignore: on the real-photo and real-scene streams, the {n_pt:,} of {n_all:,} train boxes with a "
              f"part or ambiguous prompt ({', '.join(PART_PROMPTS + AMBIGUOUS_PROMPTS)}) become ignore regions where they "
              f"cover under {args.part_ignore_below:g} of the training view", flush=True)
    if args.eval_only and args.eval_genera:
        keep = set(json.loads((root / args.eval_genera).read_text())["genera"])
        splits = {k: [it for it in v if genera[it[2][0] - 1] in keep] for k, v in splits.items()}
        print(f"--eval-genera: photos of the {len(keep & set(genera)):,} genera shared with {args.eval_genera}", flush=True)
    args.min_ratio = args.min_ratio or init["args"].get("min_ratio", 0.2)
    out_dir = root / "artifacts/detector" / args.name
    if not args.eval_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        (out_dir / "labels.json").write_text(json.dumps({"genera": genera, "families": families, "family_of": family_of.tolist()}))
    gi = {g: i for i, g in enumerate(genera)}
    if args.eval_only:
        return eval_only(root, args, init, genera, family_of, splits, size, gi, dev)

    # unboxed stream: every non-specimen training photo whose genus the detector knows (D-020: no specimens)
    t = teacher(root, out_dir / "teacher_train.npz", genera, args)
    meta = pd.read_parquet(root / args.emb / "train.parquet", columns=["uuid", "class_idx", "is_specimen"])
    sp = pd.read_parquet(root / "manifests/species.parquet", columns=["class_idx", "genus"])
    paths = pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"])
    u = meta[~meta.is_specimen.fillna(False).astype(bool)].merge(sp, on="class_idx").merge(paths, on="uuid").merge(t, on="uuid")
    u = u[u.genus.isin(gi)].reset_index(drop=True)
    held_vt = box_split_observations(root, args.boxes, ("val", "test")) if args.clean_split else None
    if held_vt is not None:
        n0 = len(u)
        u = drop_held(u, root, held_vt).reset_index(drop=True)
        print(f"D-053 clean split: {n0 - len(u):,} whole-frame photos of the box manifest's val/test observations "
              f"left out ({len(u):,} remain)", flush=True)
    if args.limit_img:
        u = u.sample(args.limit_img, random_state=args.seed).reset_index(drop=True)
    u["g"] = u.genus.map(gi)
    n_g = u.g.value_counts()
    w = u.g.map(n_g).to_numpy(float) ** -args.sampler_power
    enc = encounter_share(root, genera)                                   # per detector genus, sums to 1
    if args.encounter_mix:
        bal = (n_g.reindex(range(len(genera))).fillna(0).to_numpy() ** (1 - args.sampler_power))
        bal = bal / bal.sum()
        e = enc ** args.encounter_power; e = e / e.sum()
        target = (1 - args.encounter_mix) * bal + args.encounter_mix * e   # each genus' share of the samples
        if args.encounter_exempt_traits:                                   # audit edible_targeting_app-10
            repo = Path(__file__).resolve().parents[3]
            spx = pd.read_parquet(root / "manifests/species.parquet", columns=["scientific_name", "genus"])
            tg = set(spx[spx.scientific_name.isin(set(pd.read_csv(repo / "data/traits/species_traits.csv").scientific_name))].genus)
            ex = np.array([g in tg for g in genera])
            target = np.where(ex, np.maximum(target, bal), target)
            target = target / target.sum()
            print(f"encounter weighting: {ex.sum()} trait genera keep at least their balanced share ({target[ex].sum():.3f} of samples)", flush=True)
        w = (target / np.maximum(n_g.reindex(range(len(genera))).fillna(1).to_numpy(), 1))[u.g.to_numpy()]
        top50 = np.argsort(-enc)[:50]
        print(f"encounter mix {args.encounter_mix}: top-50 most-met genera get {target[top50].sum():.3f} of samples "
              f"(balanced alone {bal[top50].sum():.3f}; their sighting share {enc[top50].sum():.2f})", flush=True)
    if live:                     # training plant-free frames and vegetation scenes; negm: the val/test yardsticks' manifest
        negs_tr, vegs_tr, negm = negative_frames(root, args.negatives_manifest)
    hr = hr_rows = None          # --images-hr: {stored path: verified high-res copy} for the training streams
    if args.images_hr:
        hr, hr_rows, hr_info = hr_copies(root, args.images_hr)
        print(hr_line(args.images_hr, hr_info), flush=True)
    ds_img = ImgSet(root, u.path.to_numpy(), u.g.to_numpy(), np.stack(u.tidx.to_numpy()), np.stack(u.tp.to_numpy()), size, args.low_light,
                    args.photo, args.wb, hr=hr)
    if args.img_negatives > 0:
        ds_img = ImgNegatives(ds_img, negs_tr, args.img_negatives, args.photo)
        print(f"whole-frame stream: plant-free frames {args.img_negatives:g} of samples ({len(negs_tr):,} frames, "
              f"{args.negatives_manifest}), uniform target x {args.neg_image_weight}, no teacher, no box loss", flush=True)
    dl_img = DataLoader(ds_img, batch_size=args.batch_img, num_workers=args.workers_img, pin_memory=True, drop_last=True,
                        persistent_workers=True, prefetch_factor=4,
                        sampler=WeightedRandomSampler(torch.as_tensor(w), len(u), replacement=True,
                                                      generator=torch.Generator().manual_seed(args.seed)))
    train = splits["train"]
    candid_ign = {}
    if args.candid and live:
        c_items, candid_ign = candid_items(root, genera, whole=whole_all,
                                           whole_excl=tuple(x.strip() for x in args.pn_unflag.split(",") if x.strip()),
                                           held_obs=held_vt[1] if held_vt is not None else None,
                                           part=part_all, part_prompts=PART_PROMPTS + AMBIGUOUS_PROMPTS)
        seen = {it[0] for it in train}
        c_items = [it for it in c_items if it[0] not in seen]
        train = train + c_items
        print(f"D-053 candid photos: {len(c_items):,} train photos with {sum(len(it[1]) for it in c_items):,} targets "
              f"added to the boxed real-photo stream ({len(train):,} photos); {sum(len(v) for v in candid_ign.values()):,} "
              f"ignore boxes on {len(candid_ign):,} of them", flush=True)
    nb = np.bincount([lab[0] for _, _, lab in train], minlength=len(genera) + 1)
    wb = np.array([nb[lab[0]] for _, _, lab in train], float) ** -args.sampler_power
    if live:
        bx = pd.read_parquet(root / args.boxes, columns=["uuid", "genus", "fallback"]).merge(
            pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"]), on="uuid")
        fb_paths = set(bx[bx.fallback].path)
        off = set()
        if args.fallback_box_loss == "vascular_off":
            spx = pd.read_parquet(root / "manifests/species.parquet", columns=["genus", "phylum", "family"]).drop_duplicates("genus")
            nonvasc = set(spx[spx.phylum.isin(["Bryophyta", "Marchantiophyta", "Anthocerotophyta"]) |
                              spx.family.isin(["Poaceae", "Cyperaceae", "Juncaceae"])].genus)   # mosses and mats keep the frame box
            off = set(bx[bx.fallback & ~bx.genus.isin(nonvasc)].path)
        comp_items = [it for it in train if it[0] not in fb_paths]
        print(f"D-044 boxed stream: composites {args.composite}, plant-free {args.negatives} ({len(negs_tr):,} frames, "
              f"{len(vegs_tr):,} vegetation backgrounds"
              + ("" if args.negatives_manifest == NEG_EVAL_MANIFEST else f", {args.negatives_manifest}")
              + f"), fallback box loss off for {sum(it[0] in off for it in train):,} of "
              f"{len(train):,} boxed photos, photometric {args.photo}, white balance {args.wb}", flush=True)
        oi_tr = oi_items(root, "train") if args.oi else []
        sflags = scene_flags(comp_items) if args.scene or args.part_negatives > 0 else None
        scene_tr = [it for it, f in zip(comp_items, sflags) if f] if args.scene else []
        if args.oi or args.scene:
            print(f"D-046 boxed stream: Open Images plants {args.oi} ({len(oi_tr):,} photos, "
                  f"{sum(o[3] for o in oi_tr):,} with hard negatives), real scenes {args.scene} ({len(scene_tr):,} of "
                  f"{len(comp_items):,} real-box photos), anchors from {args.min_ratio}", flush=True)
        ign = {}
        if args.ignore_boxes:
            ib = pd.read_parquet(root / args.ignore_boxes, columns=["uuid", "x0", "y0", "x1", "y1"]).merge(
                pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"]), on="uuid")
            ib = ib[ib.path.isin({it[0] for it in train})]
            ign = {p: d[["x0", "y0", "x1", "y1"]].to_numpy(np.float32) for p, d in ib.groupby("path", sort=False)}
            print(f"D-046b ignore regions: {len(ib):,} rejected boxes on {len(ign):,} of {len(train):,} train photos "
                  f"(neither positive nor negative)", flush=True)
        for p_, b_ in candid_ign.items():
            ign[p_] = np.concatenate([ign[p_], b_]) if p_ in ign else b_
        pn = None
        if args.part_negatives > 0:
            # D-051: real-photo stream photos that are not scenes (fallback photos are not in comp_items), with at
            # least one whole-plant target; LiveBoxSet keeps the targets covering >= PN_MIN_FRAME of the view
            pn = {p: whole_all[p] for (p, _, _), f in zip(comp_items, sflags) if not f and whole_all[p].any()}
            nb_pn = sum(int(v.sum()) for v in pn.values())
            print(f"D-051 part negatives {args.part_negatives}: {len(pn):,} of {len(comp_items):,} real-box train photos "
                  f"(non-scene) carry {nb_pn:,} whole-plant targets; inside those covering >= {PN_MIN_FRAME:.0%} of the "
                  f"view, anchors under {args.part_negatives} x the target's area can be mined as negatives"
                  + ("" if args.inside_ignore > 0 else " (no effect: --inside-ignore is 0)"), flush=True)
            if args.pn_unflag:
                print(f"D-051 variant V2: prompts not flagged as whole plants: {args.pn_unflag}", flush=True)
            if args.pn_nested_ignore:
                nested = nested_whole_boxes(root, args.boxes, init["args"].get("fallback", "keep"), set(pn))
                for p_, b_ in nested.items():
                    ign[p_] = np.concatenate([ign[p_], b_]) if p_ in ign else b_
                print(f"D-051 variant V1: {sum(len(b_) for b_ in nested.values()):,} nested whole-plant boxes on "
                      f"{len(nested):,} part-negative photos become ignore regions", flush=True)
        if args.mine_protect > 0 or args.neg_floor_empty_only or args.no_comp_negatives:
            print(f"D-053 mining: protect IoU >= {args.mine_protect} or half a GT (0 = off)"
                  f"{f', GTs under {args.mine_protect_px:g} px only' if args.mine_protect_px else ''}; negative floor "
                  f"{args.neg_floor} on {'plant-free images only' if args.neg_floor_empty_only else 'every image'}; "
                  f"composite negatives {'off' if args.no_comp_negatives else 'on'}", flush=True)
        real_zoom = None
        if args.real_zoom_out:
            canv = negs_tr if args.real_zoom_fill == "plant-free" else vegs_tr
            real_zoom = ClutterZoomOut(root, canv, p=args.real_zoom_out, side=(1.0, args.real_zoom_side))
            print(f"D-053 real-photo zoom-out: p {args.real_zoom_out:g}, side 1-{args.real_zoom_side:g}, feathered onto "
                  f"{len(canv):,} {args.real_zoom_fill} frames", flush=True)
        comp_src = comp_items
        if args.comp_whole_only:
            comp_src = whole_cutouts(comp_items, part_all)
            print(f"D-053 composites cut out whole plants only: {len(comp_src):,} of {len(comp_items):,} real-box photos "
                  f"(candid photos included) have a box without a part or ambiguous prompt (its first such box is the "
                  f"cut-out)", flush=True)
        box_ds = LiveBoxSet(root, train, size, args.low_light, args.photo, args.wb, args.composite, args.negatives,
                            negs_tr, vegs_tr, off, comp_src, args.oi, oi_tr, args.scene, scene_tr, ignore=ign,
                            scene_zoom_out=not args.no_scene_zoom_out, whole=pn, scene_zoom_fill=args.scene_zoom_fill, hr=hr,
                            comp_negatives=not args.no_comp_negatives, real_zoom=real_zoom,
                            part=part_all, part_ignore=args.part_ignore_below)
        box_collate = collate_live
        vegs_val = negm[(negm.kind == "vegetation") & (negm.split == "val")].path.to_numpy()
        negs_val = negm[(negm.kind == "plant_free") & (negm.split == "val")].sample(1500, random_state=0).path.to_numpy()
        val_comp = LiveBoxSet(root, [it for it in splits["val"] if it[0] not in fb_paths], size, 0.0, "jitter", 0.0, 1.0, 0.0,
                              negs_val, vegs_val, set(), [it for it in splits["val"] if it[0] not in fb_paths])
        d046 = bool(args.oi or args.scene or args.select_boxes == "mean")
        scene_val = [it for it in scene_slice(root, splits["val"], "val") if it[0] not in fb_paths] if d046 else []
        oi_val = oi_items(root, "val") if d046 else []
    else:
        box_ds, box_collate = MosaicBoxSet(root, train, size, True, args.mosaic, args.low_light, hr=hr), collate
    dl_box = DataLoader(box_ds, batch_size=args.batch_box,
                        num_workers=args.workers_box, collate_fn=box_collate, pin_memory=True, drop_last=True,
                        persistent_workers=True, prefetch_factor=4,
                        sampler=WeightedRandomSampler(torch.as_tensor(wb), len(train), replacement=True,
                                                      generator=torch.Generator().manual_seed(args.seed + 1)))
    print(f"unboxed {len(u):,} photos ({u.genus.nunique()} genera), boxed {len(train):,}; {len(genera)} genera", flush=True)
    # true negatives (user rule 2026-11-30): plant-free frames among the distinct images the streams read, and among the
    # samples of a step; with --min-negative-share, stop here (before the model is built) when either is short
    p_real = 1.0 - (args.negatives + args.composite + args.oi + args.scene) if live else 1.0
    sources = {"boxed photos": [it[0] for it in train]} if p_real > 0 else {}
    if live:
        if args.composite:
            sources["composite plants"] = [it[0] for it in comp_src]
        if args.scene:
            sources["real scenes"] = [it[0] for it in scene_tr]
        if args.oi:
            sources["Open Images plants"] = [o[0] for o in oi_tr]
        if args.composite or (args.scene and args.scene_zoom_fill == "clutter" and not args.no_scene_zoom_out):
            sources["vegetation scenes"] = vegs_tr
    sources["whole-frame photos"] = u.path.to_numpy()
    share = negative_share(sources, negs_tr if live and (args.negatives or args.img_negatives) else [], args.negatives,
                           args.batch_box, args.img_negatives, args.batch_img)
    if hr is not None:           # which streams read high-res copies; photos below the training size stay in
        wh = pd.read_parquet(root / "manifests/images.parquet", columns=["path", "w", "h"])
        stored_long = pd.Series(np.fmax(wh.w.to_numpy(float), wh.h.to_numpy(float)), index=pd.Index(wh.path))
        del wh
        print(hr_usage(hr_rows, {k: v for k, v in sources.items() if k in HR_STREAMS}, size, stored_long), flush=True)
        del stored_long, hr_rows
    del sources
    print(share_line(share), flush=True)
    short = share_shortfall(share, args.min_negative_share) if args.min_negative_share else ""
    if short:
        raise SystemExit(f"--min-negative-share {args.min_negative_share:g}: {short}; not training")

    model = build(len(genera), cfg["model"]["backbone"], size, pretrained=False, head="shared", image_aux=True,
                  image_head=args.image_head, min_ratio=args.min_ratio,
                  presence=args.presence_head > 0 or init["args"].get("presence_head", 0) > 0)
    state = init["model"]
    if init_genera is not None and init_genera != genera:
        fam = pd.read_parquet(root / "manifests/species.parquet", columns=["genus", "family"]).drop_duplicates("genus")
        state, n_new = remap_genera(state, init_genera, genera, dict(zip(fam.genus, fam.family)))
        print(f"genus rows remapped {len(init_genera)} -> {len(genera)} genera ({n_new} new, from their family's mean; "
              f"{len(set(init_genera) - set(genera))} dropped)", flush=True)
    if args.min_ratio != init["args"].get("min_ratio", 0.2):
        print(f"anchors: min_ratio {init['args'].get('min_ratio', 0.2)} -> {args.min_ratio} (box regression re-learns the scales)", flush=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"init from {args.init}: missing {sorted({k.split('.')[1] + '.' + k.split('.')[2] for k in missing})}, "
          f"unexpected {sorted({k.split('.')[1] + '.' + k.split('.')[2] for k in unexpected})}", flush=True)
    fresh_head = any(k.startswith("head.image_cls") for k in missing)      # else: continuing a trained head
    if fresh_head and args.image_head == 1280:   # MobileNetV4's own ImageNet head: 960 -> 1280 conv + BN
        tm = timm.create_model(cfg["model"]["backbone"], pretrained=True)
        model.head.image_cls[1].weight.data.copy_(tm.conv_head.weight.data)
        bn = model.head.image_cls[2]
        for k in ("weight", "bias", "running_mean", "running_var"):
            getattr(bn, k).data.copy_(getattr(tm.norm_head, k).data)
        del tm
    if fresh_head:
        torch.nn.init.normal_(model.head.image_cls[-1].weight, std=0.01)
        torch.nn.init.zeros_(model.head.image_cls[-1].bias)
    model.to(dev)
    use_shift_add_depthwise(model)
    python_headers_for_triton()
    net = torch.compile(Net(model), dynamic=False)
    mean = torch.tensor(model.backbone.mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(model.backbone.std, device=dev).view(1, 3, 1, 1)
    groups = {}
    for n, p in model.named_parameters():
        kind = "bb" if n.startswith("backbone.body.") else "new" if n.startswith("head.image_cls") else "old"
        groups.setdefault((kind, p.ndim > 1), []).append(p)
    mult = {"bb": args.backbone_lr_mult, "new": 1.0, "old": 0.3}
    opt = torch.optim.AdamW([{"params": ps, "lr": args.lr * mult[k], "weight_decay": args.wd if dec else 0.0}
                             for (k, dec), ps in groups.items()], lr=args.lr)
    steps_per_epoch = len(dl_img)
    total = args.max_steps or args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    amp = torch.autocast("cuda", dtype=torch.float16)
    anchors0 = anchors_for(model, size, dev)
    levels0 = anchor_levels(model, size, dev) if args.assign != "iou" else None
    if args.assign == "atss":
        print("D-053 ATSS assignment: per GT, the 9 anchors per level nearest its centre are candidates", flush=True)
    elif args.assign == "atss_small":
        print(f"D-053 atss_small assignment: IoU >= 0.5 for every plant, plus ATSS positives for plants under "
              f"{args.atss_max_px:g} px (sqrt of box area at {size} px)", flush=True)
    elif args.assign == "atss_oi":
        print(f"D-053 atss_oi assignment: IoU >= 0.5 for every plant, plus ATSS positives for Open Images plants (human "
              f"boxes) under {args.atss_max_px:g} px (sqrt of box area at {size} px)", flush=True)
    im = pd.read_parquet(root / "manifests/images.parquet", columns=["path", "source"]).set_index("path").source
    regional = lambda items: [x for x in items if im.get(x[0]) == "gbif_regional"]
    val_reg = regional(splits["val"])
    pk = pool_kwargs(root, args)
    pool_val = regional_pool(root, "val", gi, **pk)
    if pk:
        print(f"D-053 clean split: regional pool {len(pool_val):,} {args.emb} val photos outside the box manifest's train", flush=True)
    print(f"{total:,} steps ({steps_per_epoch:,}/epoch), batch {args.batch_box}+{args.batch_img}; regional val {len(val_reg):,}", flush=True)

    log = RunLog(f"detector_{args.name}")
    log.log(0, "data", true_neg_images=share["images"], true_neg_samples=share["samples"], img_negatives=args.img_negatives,
            hr_copies=0 if hr is None else len(hr))
    neg_seen = [0, 0]                                   # plant-free samples drawn, all samples (both streams)
    model.train()
    best, best_step, step, t0, t_start = -1.0, -1, 0, time.time(), time.time()
    it_box = iter(dl_box)

    last_row = [None]

    trait_val = trait_items(root, gi, **pk) if live else []

    def evaluate_now():
        nonlocal best, best_step
        m = image_eval(model, net, splits["val"], size, family_of, dev, mean, std, args.workers_img)
        r = image_eval(model, net, val_reg, size, family_of, dev, mean, std, args.workers_img)
        mo = mosaic_eval(model, net, splits["val"], size, anchors0, dev, mean, std, args.workers_img)
        en = encounter_eval(model, net, pool_val, size, enc, dev, mean, std, args.workers_img)
        extra = {}
        if live:
            extra.update(composite_eval(model, net, val_comp, size, anchors0, dev, mean, std, args.workers_img))
            extra.update(negative_eval(model, net, root, negs_val, size, dev, mean, std, args.workers_img))
            extra.update(trait_eval(model, net, trait_val, size, len(genera), dev, mean, std, args.workers_img))
            if d046:
                extra["scene_ap50"] = evaluate(model, net, DataLoader(BoxSet(root, scene_val, size, False), batch_size=64,
                                               num_workers=args.workers_img, collate_fn=collate), anchors0, size, family_of, dev,
                                               mean, std, False, amp)["agnostic_ap50"]
                extra.update(oi_eval(model, net, oi_val, size, anchors0, dev, mean, std, args.workers_img))
        row = {**{k: v for k, v in m.items() if k != "n"}, **{f"regional_{k}": v for k, v in r.items() if k != "n"}, **mo, **en, **extra}
        log.log(step, "val", **row)
        print(f"step {step} val " + " ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)
        base = {"encounter": en["encounter_top1"], "pool": en["pool_top1"], "val": m["image_genus_top1"]}[args.select]
        boxes_term = extra["composite_ap50"] if live else mo["mosaic_agnostic_ap50"]
        if live and args.select_boxes == "mean":
            boxes_term = (extra["composite_ap50"] + extra["scene_ap50"] + extra["oi_ap50"]) / 3
        key = base + args.box_weight * boxes_term - (args.neg_weight * extra["neg_box_rate"] if live else 0.0)
        if key > best:
            best, best_step = key, step
            torch.save(ckpt(row), out_dir / "best.pt")
        last_row[0] = row
        return row

    def ckpt(row):
        return {"model": model.state_dict(), "epoch": step, "args": {**init["args"], **vars(args), "head": "shared",
                "aux_image": 1.0}, "val": row}

    evaluate_now()                                # a new head: a floor; a continued one: the baseline
    done = False
    for ep in range(args.epochs):
        for ximg, y, tidx, tp in dl_img:
            try:
                batch = next(it_box)
            except StopIteration:
                it_box = iter(dl_box)
                batch = next(it_box)
            bimgs, boxes, labels, genus = batch[:4]
            nbx = len(bimgs)
            x = ((torch.cat([bimgs, ximg]).to(dev, non_blocking=True).float() / 255) - mean) / std
            box_on = genus[3].tolist() if live else [True] * nbx
            ign, neg_ok, whole = batch[4] if live else ([None] * nbx, [True] * nbx, [None] * nbx)
            targets = [{"boxes": b.to(dev, non_blocking=True), "labels": l.to(dev, non_blocking=True), "box_loss": bool(o),
                        "ignore": None if g is None or not len(g) else g.to(dev, non_blocking=True), "negatives": bool(n),
                        "whole": wh.to(dev, non_blocking=True) if args.part_negatives > 0 and wh is not None and wh.any() else None}
                       for b, l, o, g, n, wh in zip(boxes, labels, box_on, ign, neg_ok, whole)]
            with amp:
                out = forward_raw(net, x)
            l_box, l_cls = ssd_loss_batched(model, {k: out[k][:nbx] for k in ("cls_logits", "bbox_regression")}, anchors0, targets,
                                            neg_floor=args.neg_floor, inside_ignore=args.inside_ignore,
                                            part_negatives=args.part_negatives, mine_protect=args.mine_protect,
                                            neg_floor_empty=args.neg_floor_empty_only, assign=args.assign, levels=levels0,
                                            mine_protect_px=args.mine_protect_px, atss_max_px=args.atss_max_px)
            il = out["image_logits"].float()
            # boxed stream: soft whole-frame targets (photo: its genus; composite: pasted genera by area; plant-free
            # frame: uniform, weighted --neg-image-weight); unboxed stream: its label, or with --img-negatives the
            # plant-free frames' uniform target; KD on the unboxed photos (whole_frame_loss)
            l_hard, l_kd, l_img = whole_frame_loss(il, nbx, tuple(t.to(dev) for t in genus) if live else genus.to(dev), y.to(dev),
                                                   tidx.to(dev), tp.to(dev), args.kd, args.neg_image_weight, live)
            neg_seen[0] += (int(genus[2].sum()) if live else 0) + int((y == IMG_NEG_LABEL).sum())
            neg_seen[1] += nbx + len(y)
            loss = l_box + l_cls + args.img_weight * l_img
            l_pres = None
            if args.presence_head > 0:
                l_pres = F.binary_cross_entropy_with_logits(out["presence_logit"].float(),
                                                            presence_targets(genus[2] if live else None, nbx, y).to(dev))
                loss = loss + args.presence_head * l_pres
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{total} box {l_box.item():.3f} cls {l_cls.item():.3f} hard {l_hard.item():.3f} "
                      f"kd {l_kd.item():.3f}{'' if l_pres is None else f' pres {l_pres.item():.3f}'} lr {max(sched.get_last_lr()):.2e} "
                      f"{step * (args.batch_box + args.batch_img) / (time.time() - t0):.0f} img/s", flush=True)
                log.log(step, "train", loss_box=l_box.item(), loss_cls=l_cls.item(), loss_hard=l_hard.item(), loss_kd=l_kd.item(),
                        neg_share_seen=neg_seen[0] / max(1, neg_seen[1]))
            if step % args.eval_every == 0:
                torch.save(ckpt(evaluate_now()), out_dir / "last.pt")
            if step >= total:
                done = True
                break
        if done:
            break
    row = evaluate_now() if step % args.eval_every else last_row[0]
    torch.save(ckpt(row), out_dir / "final.pt")          # the last step, whether or not it was selected
    print(f"true negatives drawn: {neg_seen[0]:,} of {neg_seen[1]:,} samples ({neg_seen[0] / max(1, neg_seen[1]):.2%}; "
          f"expected {share['samples']:.2%})", flush=True)
    if args.max_steps:
        print(f"smoke run: best selection metric ({args.select}) {best:.4f} at step {best_step}; no test", flush=True)
        log.close()
        return
    ck = torch.load(out_dir / "best.pt", map_location=dev, weights_only=True)
    model.load_state_dict(ck["model"])
    test = image_eval(model, net, splits["test"], size, family_of, dev, mean, std, args.workers_img)
    test.update(mosaic_eval(model, net, splits["test"], size, anchors0, dev, mean, std, args.workers_img))
    test.update(encounter_eval(model, net, regional_pool(root, "test", gi), size, enc, dev, mean, std, args.workers_img))
    if live:
        negs_test = negm[(negm.kind == "plant_free") & (negm.split == "test")].sample(1500, random_state=0).path.to_numpy()
        test_items = [it for it in splits["test"] if it[0] not in fb_paths]
        test_comp = LiveBoxSet(root, test_items, size, 0.0, "jitter", 0.0, 1.0, 0.0, negs_test,
                               negm[(negm.kind == "vegetation") & (negm.split == "test")].path.to_numpy(), set(), test_items)
        test.update(composite_eval(model, net, test_comp, size, anchors0, dev, mean, std, args.workers_img))
        test.update(negative_eval(model, net, root, negs_test, size, dev, mean, std, args.workers_img))
        test.update(trait_eval(model, net, trait_items(root, gi, "test"), size, len(genera), dev, mean, std, args.workers_img))
        sc = [it for it in scene_slice(root, splits["test"], "test") if it[0] not in fb_paths]
        for tag, app in (("scene", False), ("scene_app", True)):
            test[f"{tag}_ap50"] = evaluate(model, net, DataLoader(BoxSet(root, sc, size, False), batch_size=64, num_workers=args.workers_img,
                                                                 collate_fn=collate), anchors0, size, family_of, dev, mean, std, False, amp, app)["agnostic_ap50"]
        test.update(oi_eval(model, net, oi_items(root, "test"), size, anchors0, dev, mean, std, args.workers_img))
    det = evaluate(model, net, DataLoader(BoxSet(root, splits["test"], size, False), batch_size=64, num_workers=args.workers_img,
                                          collate_fn=collate), anchors0, size, family_of, dev, mean, std, False, amp)
    print(f"best step {best_step}: test {test} | detection {det}", flush=True)
    log.log(best_step, "test", **{k: v for k, v in {**det, **test}.items() if k != "n"})
    log.summary("detector_live", name=args.name, init=args.init, image_head=args.image_head, kd=args.kd, low_light=args.low_light,
                epochs=args.epochs, steps=step, best_step=best_step, n_unboxed=len(u), hours=round((time.time() - t_start) / 3600, 2),
                **{f"val_{k}": round(v, 4) for k, v in ck["val"].items()},
                **{f"test_{k}": round(v, 4) for k, v in test.items() if k != "n"},
                mosaic=args.mosaic, encounter_mix=args.encounter_mix, encounter_power=args.encounter_power, select=args.select, test_agnostic_ap50=round(det["agnostic_ap50"], 4), test_ap50=round(det["ap50"], 4),
                preset=args.preset, size=size, oi=args.oi, scene=args.scene, min_ratio=args.min_ratio, boxes=args.boxes,
                negatives_manifest=args.negatives_manifest, img_negatives=args.img_negatives,
                true_neg_images=round(share["images"], 4), true_neg_samples=round(share["samples"], 4),
                neg_share_seen=round(neg_seen[0] / max(1, neg_seen[1]), 4), images_hr=args.images_hr,
                hr_copies=0 if hr is None else len(hr))
    log.close()


if __name__ == "__main__":
    main()
