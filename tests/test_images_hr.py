"""--images-hr in the live trainer (train_live_head; user 2026-11-30: train at 576 and 720 px on the higher-resolution
photos, keep the photos below the training resolution in, include true negatives), on synthetic inputs (run: python
tests/test_images_hr.py; CPU, no data):
  - off (no --images-hr) the training streams' samples and batches, and the losses on them, are those of the code
    before the flag (frozen copies of the decode paths below): the real-photo, real-scene, composite, plant-free and
    Open Images draws of the boxed stream, the whole-frame stream and the mosaic recipe; a manifest that maps none of
    the photos changes nothing either;
  - hr_copies maps a stored path to its copy only for a status 'ok' row with path_hr, a uuid in images.parquet and the
    file on disk; every other photo (skipped_small, rejected_mismatch, failed, no status, a missing copy, not in the
    manifest) keeps its stored copy, and a copy whose status is not 'ok' is never decoded even when its file exists;
  - the real-photo, real-scene, composite and whole-frame streams decode the copy; plant-free frames (boxed and
    whole-frame streams), vegetation scenes and Open Images photos never do, even when the map lists a copy of them,
    and no photo is dropped;
  - a synthetic copy at 2x gives the stored copy's boxes after the crop and resize, within interpolation error."""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.detection._utils import BoxCoder
from torchvision.transforms import v2

from transferner.train import train_detector as tdet
from transferner.train import train_live_head as tlh
from transferner.train.train_detector import (WHOLE_BIT, BoxSet, collate, field_degrade, photometric, ssd_loss_batched,
                                              white_balance)
from transferner.train.train_live_head import (HR_STREAMS, HrCopies, ImgSet, LiveBoxSet, MosaicBoxSet, box_iou_1,
                                               collate_live, hr_copies, hr_line, hr_usage, paste, whole_frame_loss)

S = 128


# ------------------------------------------------------------------------------------------ frozen pre-flag code
def _sample_whole_d051(ds, i):
    """train_detector.BoxSet.sample_whole as it was before --images-hr (verbatim body, self -> ds)."""
    path, frac, lab = ds.items[i]
    img = decode_image(str(ds.root / path), mode=ImageReadMode.RGB)
    h, w = img.shape[-2:]
    ig = ds.ignore.get(path)
    n_ig = 0 if ig is None else len(ig)
    wh = ds.whole.get(path)
    if wh is not None:
        assert len(wh) == len(lab), f"{path}: {len(wh)} whole-plant flags for {len(lab)} boxes"
        lab_t = np.where(wh, lab | WHOLE_BIT, lab)
    else:
        lab_t = lab
    allf = np.concatenate([frac, ig]).astype(np.float32) if n_ig else frac
    alll = np.concatenate([lab_t, np.zeros(n_ig, lab.dtype)]) if n_ig else lab_t    # 0 marks an ignore box
    px = torch.tensor(allf) * torch.tensor([w, h, w, h])
    if ds.zoom_fn is not None:
        img, px = ds.zoom_fn(img, px)
        h, w = img.shape[-2:]
    boxes = tv_tensors.BoundingBoxes(px, format="XYXY", canvas_size=(h, w))
    img, tgt = ds.tf(tv_tensors.Image(img), {"boxes": boxes, "labels": torch.as_tensor(alll)})
    img = img.as_subclass(torch.Tensor)
    if ds.train:
        if ds.wb_p and float(torch.rand(())) < ds.wb_p:
            img = white_balance(img)
        img = field_degrade(img, ds.size, ds.low_light_p)
    b, l = tgt["boxes"].as_subclass(torch.Tensor).float(), tgt["labels"].long()
    m = l == 0
    if wh is None:
        return img, b[~m], l[~m], int(lab[0]), b[m], torch.zeros(int((~m).sum()), dtype=torch.bool)
    whole = (l & WHOLE_BIT) != 0
    l = l & ~WHOLE_BIT
    return img, b[~m], l[~m], int(lab[0]), b[m], whole[~m]


def _composite_d051(ds):
    """train_live_head.LiveBoxSet.composite as it was before --images-hr (verbatim body, self -> ds)."""
    S_ = ds.size
    img = ds._bg(ds.vegs).clone()
    boxes, labels, areas = [], [], []
    for _ in range(int(torch.randint(1, 4, ()))):
        path, frac, lab = ds.comp_items[int(torch.randint(0, len(ds.comp_items), ()))]
        src = decode_image(str(ds.root / path), mode=ImageReadMode.RGB)
        h, w = src.shape[-2:]
        x0, y0, x1, y1 = (np.asarray(frac[0], np.float32) * np.array([w, h, w, h], np.float32)).tolist()
        mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
        cx0, cy0, cx1, cy1 = max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx) + 1), min(h, int(y1 + my) + 1)
        crop = src[:, cy0:cy1, cx0:cx1]
        if crop.shape[1] < 16 or crop.shape[2] < 16:
            continue
        scale = float(torch.empty(()).uniform_(0.15, 0.5)) * S_ / max(crop.shape[1:])
        nh, nw = max(8, int(crop.shape[1] * scale)), max(8, int(crop.shape[2] * scale))
        crop = v2.functional.resize(crop, [nh, nw], antialias=True)
        if float(torch.rand(())) < 0.5:
            crop = crop.flip(-1)
        for _try in range(8):                                        # avoid covering earlier pastes
            px, py = int(torch.randint(0, S_ - nw + 1, ())), int(torch.randint(0, S_ - nh + 1, ()))
            b = torch.tensor([px + (x0 - cx0) * scale, py + (y0 - cy0) * scale, px + (x1 - cx0) * scale, py + (y1 - cy0) * scale])
            if not boxes or float(box_iou_1(b, torch.stack(boxes)).max()) < 0.2:
                break
        paste(img, crop, px, py, int(torch.randint(4, 17, ())))
        boxes.append(b.clamp(0, S_)); labels.append(int(lab[0])); areas.append(float((b[2] - b[0]) * (b[3] - b[1])))
    img = ds._finish(img)
    if not boxes:
        return img, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), ds._soft([], [], uniform=False, box_loss=False)
    return img, torch.stack(boxes).float(), torch.tensor(labels), ds._soft([l - 1 for l in labels], areas)


class _ImgSetD051(Dataset):
    """train_live_head.ImgSet as it was before --images-hr (verbatim body)."""

    def __init__(self, root, paths, labels, tidx, tp, size, low_light_p, photo="ssd", wb_p=0.0):
        self.root, self.paths, self.labels, self.tidx, self.tp = root, paths, labels, tidx, tp
        self.size, self.low_light_p, self.wb_p = size, low_light_p, wb_p
        self.tf = v2.Compose([v2.RandomResizedCrop(size, scale=(0.2, 1.0), antialias=True), v2.RandomHorizontalFlip(),
                              photometric(photo)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self.tf(decode_image(str(self.root / self.paths[i]), mode=ImageReadMode.RGB))
        if self.wb_p and float(torch.rand(())) < self.wb_p:
            img = white_balance(img)
        img = field_degrade(img, self.size, self.low_light_p)
        return img, int(self.labels[i]), torch.from_numpy(self.tidx[i].astype(np.int64)), torch.from_numpy(self.tp[i].astype(np.float32))


class _BoxSetD051(BoxSet):
    def sample_whole(self, i):
        return _sample_whole_d051(self, i)


class _LiveBoxSetD051(LiveBoxSet):
    """LiveBoxSet with every decode path as it was before --images-hr (dispatch, plant-free frames and Open Images are
    code the flag does not touch)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.full.__class__ = _BoxSetD051
        if self.scene is not None:
            self.scene.__class__ = _BoxSetD051

    def composite(self):
        return _composite_d051(self)


def _mosaic_d051(*a, **kw):
    ds = MosaicBoxSet(*a, **kw)
    ds.full.__class__ = ds.tile.__class__ = _BoxSetD051
    return ds


# ------------------------------------------------------------------------------------------ helpers
def _eq(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _noise(root: Path, rel: str, h: int, w: int, seed: int) -> str:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)).save(root / rel)
    return rel


def _smooth(h: int, w: int, seed: int = 0) -> np.ndarray:
    """A smooth picture sampled at h x w from one continuous function: the same image at any resolution."""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    y, x = (y + 0.5) / h, (x + 0.5) / w
    img = np.zeros((h, w, 3))
    for c in range(3):
        for _ in range(4):
            fx, fy, ph = r.uniform(0.5, 3), r.uniform(0.5, 3), r.uniform(0, 6.28)
            img[..., c] += np.sin(2 * np.pi * (fx * x + fy * y) + ph)
    return ((img + 4) / 8 * 200 + 25).clip(0, 255).astype(np.uint8)


FRAC = [np.array([[0.05, 0.05, 0.95, 0.95], [0.1, 0.6, 0.5, 0.9], [0.6, 0.1, 0.8, 0.3]], np.float32),
        np.array([[0.2, 0.2, 0.9, 0.8]], np.float32),
        np.array([[0.0, 0.0, 0.3, 0.3], [0.4, 0.4, 1.0, 1.0]], np.float32),
        np.array([[0.1, 0.1, 0.6, 0.9], [0.5, 0.2, 0.7, 0.4]], np.float32)]
LABS = [np.array([3, 4, 5]), np.array([7]), np.array([2, 9]), np.array([6, 8])]


def _world(root: Path):
    """Four boxed photos (stored copies under images/), plant-free frames, vegetation scenes, one Open Images photo."""
    items = [(_noise(root, f"images/a{k}/u{k}.jpg", 150 + 20 * k, 200, k), FRAC[k], LABS[k]) for k in range(4)]
    negs = np.array([_noise(root, f"raw/negatives/n{k}.jpg", 160, 210, 10 + k) for k in range(3)], dtype=object)
    vegs = np.array([_noise(root, f"raw/negatives/v{k}.jpg", 170, 230, 20 + k) for k in range(2)], dtype=object)
    oi = [(_noise(root, "raw/openimages/o0.jpg", 180, 240, 30), np.array([[0.1, 0.1, 0.5, 0.6]], np.float32),
           np.array([[0.6, 0.6, 0.9, 0.9]], np.float32), True)]
    return items, negs, vegs, oi


def _live_kw(root, items, negs, vegs, oi, fill="flat"):
    return dict(root=root, items=items, size=S, low_light_p=0.2, photo="jitter", wb_p=0.3, p_comp=0.25, p_neg=0.15,
                negs=negs, vegs=vegs, fallback_off={items[1][0]}, comp_items=items, p_oi=0.15, oi_items=oi, p_scene=0.15,
                scene_items=items[2:], ignore={items[0][0]: np.array([[0.62, 0.62, 0.7, 0.7]], np.float32)},
                whole={items[0][0]: np.array([True, False, False])}, scene_zoom_fill=fill)


def _img_stream(cls, root, items, **kw):
    r = np.random.default_rng(1)
    paths = np.array([it[0] for it in items] + [_noise(root, "images/b0/w0.jpg", 140, 190, 40)], dtype=object)
    n = len(paths)
    return cls(root, paths, r.integers(0, 30, n), r.integers(0, 30, (n, 10)).astype(np.int16),
               r.random((n, 10)).astype(np.float16), S, 0.2, "jitter", 0.3, **kw)


NONE_MAPPED = HrCopies(["images/zz/elsewhere.jpg"], ["images_hr/zz/elsewhere.jpg"])


# ------------------------------------------------------------------------------------------ off = as before
def test_boxed_stream_unchanged_without_images_hr():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items, negs, vegs, oi = _world(root)
        for fill in ("flat", "clutter"):
            kw = _live_kw(root, items, negs, vegs, oi, fill)
            old = _LiveBoxSetD051(**kw)
            news = [LiveBoxSet(**kw), LiveBoxSet(**kw, hr=HrCopies([], [])), LiveBoxSet(**kw, hr=NONE_MAPPED)]
            for s in range(25):
                for i in range(len(items)):
                    torch.manual_seed(s)
                    ref = old[i]
                    for new in news:
                        torch.manual_seed(s)
                        assert _eq(ref, new[i]), (fill, s, i)
            w = torch.tensor([1.0, 2.0, 0.5, 1.0])

            def batches(ds, workers):
                torch.manual_seed(5)
                dl = DataLoader(ds, batch_size=4, num_workers=workers, collate_fn=collate_live, drop_last=True,
                                sampler=WeightedRandomSampler(w, 16, replacement=True, generator=torch.Generator().manual_seed(1)))
                return list(dl)
            for workers in (0, 2):
                ref = batches(old, workers)
                for new in news:
                    assert _eq(ref, batches(new, workers))


def test_whole_frame_stream_and_mosaics_unchanged_without_images_hr():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items, *_ = _world(root)
        old = _img_stream(_ImgSetD051, root, items)
        news = [_img_stream(ImgSet, root, items), _img_stream(ImgSet, root, items, hr=HrCopies([], [])),
                _img_stream(ImgSet, root, items, hr=NONE_MAPPED)]
        for s in range(10):
            for i in range(len(old)):
                torch.manual_seed(s)
                ref = old[i]
                for new in news:
                    torch.manual_seed(s)
                    assert _eq(ref, new[i])
        w = torch.ones(len(old))

        def batches(ds):
            torch.manual_seed(7)
            dl = DataLoader(ds, batch_size=4, num_workers=2, drop_last=True,
                            sampler=WeightedRandomSampler(w, 12, replacement=True, generator=torch.Generator().manual_seed(0)))
            return list(dl)
        ref = batches(old)
        for new in news:
            assert _eq(ref, batches(new))
        mold = _mosaic_d051(root, items, S, True, 0.5, 0.2)
        mnews = [MosaicBoxSet(root, items, S, True, 0.5, 0.2), MosaicBoxSet(root, items, S, True, 0.5, 0.2, hr=NONE_MAPPED)]
        for s in range(10):
            for i in range(len(items)):
                torch.manual_seed(s)
                ref = mold[i]
                for new in mnews:
                    torch.manual_seed(s)
                    assert _eq(ref, new[i])


def test_losses_on_the_batches_unchanged_without_images_hr():
    """One step's boxed batch (LiveBoxSet + collate_live) and whole-frame batch: the SSD loss and the whole-frame loss,
    with their gradients, on the frozen code's batches and on the new code's (no --images-hr, and a manifest that maps
    none of the photos) are bit-identical."""
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items, negs, vegs, oi = _world(root)
        kw = _live_kw(root, items, negs, vegs, oi)
        r = np.random.default_rng(0)
        xy = r.uniform(0, S - 10, (300, 2))
        anchors = torch.tensor(np.c_[xy, np.minimum(xy + r.uniform(8, 100, (300, 2)), S)], dtype=torch.float32)
        model = SimpleNamespace(box_coder=BoxCoder(weights=(10.0, 10.0, 5.0, 5.0)), neg_to_pos_ratio=3)

        def step(box_ds, img_ds):
            torch.manual_seed(11)
            bb = collate_live([box_ds[i % len(items)] for i in range(8)])
            ib = [img_ds[i] for i in range(len(img_ds))]
            y = torch.tensor([b[1] for b in ib])
            tidx, tp = torch.stack([b[2] for b in ib]), torch.stack([b[3] for b in ib])
            g = torch.Generator().manual_seed(3)
            reg = torch.randn(8, len(anchors), 4, generator=g, requires_grad=True)
            logits = torch.randn(8, len(anchors), 12, generator=g, requires_grad=True)
            il = (2 * torch.randn(8 + len(y), 30, generator=g)).requires_grad_(True)
            targets = [{"boxes": b, "labels": l, "box_loss": bool(o), "ignore": ig if len(ig) else None,
                        "negatives": bool(n), "whole": None}
                       for b, l, o, ig, n in zip(bb[1], bb[2], bb[3][3].tolist(), bb[4][0], bb[4][1])]
            lb, lc = ssd_loss_batched(model, {"bbox_regression": reg, "cls_logits": logits}, anchors, targets, neg_floor=32,
                                      inside_ignore=0.5)
            lh, lk, li = whole_frame_loss(il, 8, bb[3], y, tidx, tp, 0.5, 0.5, True)
            (lb + lc + li).backward()
            return bb, (lb.detach(), lc.detach(), lh.detach(), lk.detach(), li.detach(), reg.grad, logits.grad, il.grad)
        ref = step(_LiveBoxSetD051(**kw), _img_stream(_ImgSetD051, root, items))
        assert ref[1][1] > 0 and ref[1][2] > 0
        for hr in (None, NONE_MAPPED):
            got = step(LiveBoxSet(**kw, hr=hr), _img_stream(ImgSet, root, items, hr=hr))
            assert _eq(ref[0], got[0]) and _eq(ref[1], got[1])


# ------------------------------------------------------------------------------------------ the manifest
def _hr_manifest(root: Path, items):
    """u0 ok; u1 skipped_small; u2 rejected_mismatch and u3 failed, each with a (wrong) path_hr whose file exists; u4 ok
    with its copy missing; u5 ok but not in images.parquet; u6 ok without path_hr; u7 no status; u8 not in the manifest."""
    (root / "manifests").mkdir(exist_ok=True)
    paths = [it[0] for it in items] + [_noise(root, f"images/c{k}/u{k}.jpg", 120, 160, 50 + k) for k in range(4, 9)]
    uuids = [f"u{k}" for k in range(len(paths))]
    pd.DataFrame({"uuid": uuids[:5] + uuids[6:], "path": paths[:5] + paths[6:],
                  "w": [200] * 4 + [160] * 4, "h": [150, 170, 190, 210] + [120] * 4}).to_parquet(root / "manifests/images.parquet")
    hrp = [p.replace("images/", "images_hr/", 1) for p in paths]
    for k in (0, 2, 3):                                  # the ok copy and two copies that must never be read
        _noise(root, hrp[k], 2 * (150 + 20 * k), 400, 100 + k)
    _noise(root, hrp[5], 240, 320, 105)
    _noise(root, hrp[6], 240, 320, 106)
    st = ["ok", "skipped_small", "rejected_mismatch", "failed", "ok", "ok", "ok", None]
    m = pd.DataFrame({"uuid": uuids[:8], "path_hr": [hrp[0], None, hrp[2], hrp[3], hrp[4], hrp[5], None, None],
                      "w_hr": [400, None, 400, 400, 400, 320, None, None], "h_hr": [300, None, 380, 420, 300, 240, None, None],
                      "status": pd.array(st, dtype="string"), "phash_dist": [2, None, 20, None, 1, 0, 3, None]})
    m["w_hr"], m["h_hr"] = m.w_hr.astype("Int64"), m.h_hr.astype("Int64")
    m.to_parquet(root / "manifests/images_hr.parquet")
    return paths, hrp


def test_hr_copies_maps_only_verified_copies_on_disk():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items, *_ = _world(root)
        paths, hrp = _hr_manifest(root, items)
        hr, rows, info = hr_copies(root, "manifests/images_hr.parquet")
        assert len(hr) == 1 and list(rows.path) == [paths[0]] and list(rows.path_hr) == [hrp[0]]
        assert rows["long"].tolist() == [400.0]
        assert hr.get(paths[0]) == hrp[0] and hr.get(paths[0], "x") == hrp[0]
        for p in paths[1:]:
            assert hr.get(p) is None and hr.get(p, p) == p                       # fallback: the stored copy
        assert info == {"rows": 8, "status": {"ok": 4, "skipped_small": 1, "rejected_mismatch": 1, "failed": 1,
                                              "<missing>": 1}, "usable": 1, "ok_without_path": 1, "not_in_images": 1,
                        "missing_on_disk": 1}
        line = hr_line("manifests/images_hr.parquet", info)
        assert line.startswith("--images-hr manifests/images_hr.parquet: 1 usable high-res copies of 8 rows (ok 4, ")
        assert "1 ok without path, 1 not in images, 1 missing on disk" in line
        stored_long = pd.Series([200.0] * 4 + [160.0] * 5, index=pd.Index(paths))
        use = hr_usage(rows, {"boxed photos": paths[:4], "whole-frame photos": np.array(paths, dtype=object)}, 180, stored_long)
        assert use == ("high-res copies read: boxed photos 1 of 4, whole-frame photos 1 of 9; every other photo reads its "
                       "stored copy; read at a long side below the 180 px training size (kept): boxed photos 0, "
                       "whole-frame photos 5")
        assert set(HR_STREAMS) == {"boxed photos", "real scenes", "composite plants", "whole-frame photos"}


def test_hr_copies_lookup_matches_a_dict():
    r = np.random.default_rng(0)
    stored = [f"images/{r.integers(0, 256):02x}/{r.integers(0, 1 << 40):x}.jpg" for _ in range(3000)]
    stored = list(dict.fromkeys(stored))
    d = {p: p.replace("images/", "images_hr/", 1) for p in stored[::2]}
    hr = HrCopies(list(d), list(d.values()))
    for p in stored + ["", "images/", "images/zz", "zzz", "images_hr/00/a.jpg"]:
        assert hr.get(p, p) == d.get(p, p)
    assert hr.get(np.array(stored, dtype=object)[0], None) == d.get(stored[0])
    with pytest.raises(AssertionError):
        HrCopies(["a", "a"], ["x", "y"])
    assert HrCopies([], []).get("a", "a") == "a" and len(HrCopies([], [])) == 0


def _recording():
    seen = []

    def rec(path, *a, **kw):
        seen.append(str(path))
        return decode_image(path, *a, **kw)
    return seen, rec


def test_each_stream_reads_the_copy_and_only_ok_copies():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items, negs, vegs, oi = _world(root)
        paths, hrp = _hr_manifest(root, items)
        hr, _, _ = hr_copies(root, "manifests/images_hr.parquet")
        never = {str(root / hrp[k]) for k in range(1, 9)}                       # every copy but u0's
        kw = _live_kw(root, items, negs, vegs, oi, "clutter")
        streams = {"real": dict(p_comp=0.0, p_neg=0.0, p_oi=0.0, p_scene=0.0),
                   "scene": dict(p_comp=0.0, p_neg=0.0, p_oi=0.0, p_scene=1.0, scene_items=items[:3]),
                   "composite": dict(p_comp=1.0, p_neg=0.0, p_oi=0.0, p_scene=0.0),
                   "mix": dict()}
        for name, over in streams.items():
            ds = LiveBoxSet(**{**kw, **over}, hr=hr)
            seen, rec = _recording()
            with mock.patch.object(tdet, "decode_image", rec), mock.patch.object(tlh, "decode_image", rec):
                torch.manual_seed(0)
                for s in range(40):
                    ds[s % len(items)]
            assert not never & set(seen), name
            assert str(root / items[0][0]) not in seen, name                    # u0 is always read from its copy
            assert str(root / hrp[0]) in seen, name
            assert {str(root / it[0]) for it in items[1:]} & set(seen), name     # photos without a copy stay in
            if name == "mix":                                                    # the other draws keep their files
                assert {str(root / p) for p in negs} & set(seen) and {str(root / p) for p in vegs} & set(seen)
                assert str(root / oi[0][0]) in seen
        img = _img_stream(ImgSet, root, items, hr=hr)
        seen, rec = _recording()
        with mock.patch.object(tlh, "decode_image", rec):
            for i in range(len(img)):
                x = img[i]
                assert x[0].shape == (3, S, S)
        assert seen == [str(root / hrp[0])] + [str(root / p) for p in img.paths[1:]]      # nothing dropped
        mos = MosaicBoxSet(root, items, S, True, 0.5, 0.2, hr=hr)
        seen, rec = _recording()
        with mock.patch.object(tdet, "decode_image", rec):
            torch.manual_seed(0)
            for s in range(20):
                mos[s % len(items)]
        assert str(root / hrp[0]) in seen and str(root / items[0][0]) not in seen and not never & set(seen)


def test_plant_free_vegetation_and_open_images_never_read_a_copy_even_when_mapped():
    """The streams that must keep their stored copies have no lookup at all. On the real data their paths (raw/...)
    are never keys of the copy map (images/...), so the test above would pass even if they had one; here the map lists
    every plant-free frame, vegetation scene and Open Images photo with a copy on disk, and none of those is decoded:
    not by the boxed stream's plant-free frames, composite backgrounds, real-scene clutter zoom-out or Open Images
    draws, nor by the whole-frame stream's plant-free frames (--img-negatives)."""
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items, negs, vegs, oi = _world(root)
        others = [*negs, *vegs, oi[0][0]]
        traps = [_noise(root, "trap/" + p, 160, 210, 60 + k) for k, p in enumerate(others)]
        copy0 = _noise(root, items[0][0].replace("images/", "images_hr/", 1), 300, 400, 70)
        hr = HrCopies([items[0][0], *others], [copy0, *traps])
        trap_files = {str(root / p) for p in traps}
        kw = {**_live_kw(root, items, negs, vegs, oi, "clutter"), "p_neg": 0.3, "p_comp": 0.25, "p_oi": 0.2,
              "p_scene": 0.15, "scene_items": items}
        ds = LiveBoxSet(**kw, hr=hr)
        seen, rec = _recording()
        with mock.patch.object(tdet, "decode_image", rec), mock.patch.object(tlh, "decode_image", rec):
            torch.manual_seed(0)
            for s in range(150):
                ds[s % len(items)]
        assert not trap_files & set(seen)
        assert str(root / copy0) in seen                                         # the boxed photo does read its copy
        for p in others:                                                         # each one read, from its stored file
            assert str(root / p) in seen, p
        img = tlh.ImgNegatives(_img_stream(ImgSet, root, items, hr=hr), negs, 0.6, "jitter")
        seen, rec = _recording()
        with mock.patch.object(tlh, "decode_image", rec):
            torch.manual_seed(0)
            for s in range(40):
                img[s % len(img)]
        assert not trap_files & set(seen)
        assert {str(root / p) for p in negs} <= set(seen) and str(root / copy0) in seen


# ------------------------------------------------------------------------------------------ same boxes at 2x
def _two_copies(root: Path):
    """One smooth photo stored at 256 x 192 and its copy at 512 x 384 (the same image), plus a vegetation scene."""
    Image.fromarray(_smooth(192, 256)).save(_mk(root, "images/aa/u1.png"))
    Image.fromarray(_smooth(384, 512)).save(_mk(root, "images_hr/aa/u1.png"))
    Image.fromarray(_smooth(200, 300, 5)).save(_mk(root, "raw/negatives/v0.png"))
    return HrCopies(["images/aa/u1.png"], ["images_hr/aa/u1.png"])


def _mk(root: Path, rel: str) -> Path:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    return root / rel


def test_a_2x_copy_gives_the_same_boxes_after_the_crop_and_resize():
    """Eval view (resize only): the same boxes exactly. Training views, same seed: RandomIoUCrop and RandomZoomOut draw
    fractions of the image, so the crop is the same up to integer truncation (under 1 px of the stored copy); on a
    boundary case their accept tests (a box centre inside the crop, the IoU option) can take another trial, so a few
    of the seeds draw another crop altogether. Composites with frame-filling cut-outs: the same boxes."""
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        hr = _two_copies(root)
        frac = np.array([[0.05, 0.1, 0.6, 0.9], [0.5, 0.2, 0.95, 0.7], [0.3, 0.55, 0.45, 0.8]], np.float32)
        items = [("images/aa/u1.png", frac, np.array([3, 4, 5]))]
        a, b = BoxSet(root, items, S, False)[0], BoxSet(root, items, S, False, hr=hr)[0]
        assert torch.allclose(a[1], b[1], atol=1e-4) and torch.equal(a[2], b[2])
        assert (a[0].float() - b[0].float()).abs().mean() < 1.0                 # interpolation error, 0-255
        base = dict(root=root, items=items, size=S, low_light_p=0.2, photo="jitter", wb_p=0.3, p_neg=0.0, negs=[],
                    vegs=["raw/negatives/v0.png"], fallback_off=set(), comp_items=items)
        for name, kw in (("real photo (zoom-out)", dict(p_comp=0.0)),
                         ("real scene (flat zoom-out)", dict(p_comp=0.0, p_scene=1.0, scene_items=items))):
            st_ds, hr_ds = LiveBoxSet(**base, **kw), LiveBoxSet(**base, **kw, hr=hr)
            n, agree, img_err = 60, 0, []
            for s in range(n):
                torch.manual_seed(s)
                x = st_ds[0]
                torch.manual_seed(s)
                y = hr_ds[0]
                if x[1].shape == y[1].shape and (not len(x[1]) or float((x[1] - y[1]).abs().max()) <= 2.0):
                    agree += 1
                    assert torch.equal(x[2], y[2])
                    img_err.append(float((x[0].float() - y[0].float()).abs().mean()))
            assert agree >= 0.9 * n, (name, agree)
            assert np.median(img_err) < 1.5 and max(img_err) < 4.0, (name, np.median(img_err), max(img_err))
        whole = [("images/aa/u1.png", np.array([[0.02, 0.03, 0.98, 0.97]], np.float32), np.array([6]))]
        kw = {**base, "items": whole, "comp_items": whole, "p_comp": 1.0}
        st_ds, hr_ds = LiveBoxSet(**kw), LiveBoxSet(**kw, hr=hr)
        for s in range(30):
            torch.manual_seed(s)
            x = st_ds[0]
            torch.manual_seed(s)
            y = hr_ds[0]
            assert x[1].shape == y[1].shape and torch.allclose(x[1], y[1], atol=1e-3), s
            assert _eq(x[2], y[2]) and _eq(x[3], y[3])
            assert (x[0].float() - y[0].float()).abs().mean() < 2.0


# ------------------------------------------------------------------------------------------ main()
def _run_main(argv, root):
    from torch import _dynamo
    limit = _dynamo.config.recompile_limit
    try:
        with mock.patch.object(sys, "argv", ["train_live_head", *argv]), mock.patch.dict(os.environ, {"TRANSFERNER_DATA": str(root)}):
            tlh.main()
    finally:
        _dynamo.config.recompile_limit = limit


def test_main_checks_images_hr_before_reading_data():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        for bad in (["--preset", "d046", "--images-hr", "manifests/images_hr.parquet"],          # no such manifest
                    ["--eval-only", "x.pt", "--images-hr", "manifests/images_hr.parquet"],
                    ["--preset", "d046", "--min-negative-share", "1.0"]):
            with pytest.raises(SystemExit) as e:
                _run_main(bad, root)
            assert e.value.code == 2
        (root / "manifests").mkdir()
        pd.DataFrame({"uuid": [], "path_hr": [], "status": []}).to_parquet(root / "manifests/images_hr.parquet")
        with pytest.raises(FileNotFoundError):                               # the checks pass: on to the init checkpoint
            _run_main(["--preset", "d046", "--images-hr", "manifests/images_hr.parquet"], root)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
