"""True negatives in the live trainer (train_live_head --negatives-manifest, --img-negatives, --min-negative-share; user
rule 2026-11-30: plant-free frames are at least 10% of the training images and of the samples), on synthetic inputs
(run: python tests/test_negative_share.py; CPU, no data):
  - at --img-negatives 0 the whole-frame stream's samples and batches, and the whole-frame loss with its gradients,
    are those of the code before the flag (frozen copies below), live recipe and mosaic recipe alike;
  - a whole-frame-stream plant-free frame is made exactly as LiveBoxSet.negative makes the boxed stream's (same
    draws, same pixels), has no teacher, and costs what it costs in the boxed stream: moving one between the streams
    leaves the loss unchanged, and it adds nothing to the KD term;
  - the default --negatives-manifest gives the arrays the old inline code read; another manifest drops train frames
    that are the yardsticks' val/test frames or missing on disk, and the yardsticks keep the default manifest;
  - the image and sample shares, the shortfall messages, and main()'s checks before any data is read."""
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

from transferner.train import train_live_head as tlh
from transferner.train.train_detector import field_degrade, photometric, white_balance
from transferner.train.train_live_head import (IMG_NEG_LABEL, K_SOFT, NEG_EVAL_MANIFEST, SHARE_TOL, ImgNegatives, ImgSet,
                                               LiveBoxSet, frames_needed, img_negatives_needed, negative_frames,
                                               negative_share, sample_share, share_line, share_shortfall, whole_frame_loss)

S = 96


# ------------------------------------------------------------------------------------------ frozen pre-flag code
class _ImgSetD051(Dataset):
    """train_live_head.ImgSet as it was before --img-negatives (verbatim body)."""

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


def _image_loss_d051(il, nbx, genus, y, tidx, tp, kd, neg_image_weight, live, dev="cpu"):
    """The training step's whole-frame loss as it was inline in main() before --img-negatives (verbatim body,
    args.kd -> kd, args.neg_image_weight -> neg_image_weight)."""
    if live:
        sidx, sw, uni, _ = (t.to(dev) for t in genus)
        lpb = F.log_softmax(il[:nbx], -1)
        per = -(sw * lpb.gather(1, sidx)).sum(1)
        per = torch.where(uni, -neg_image_weight * lpb.mean(1), per)
        has = uni | (sw.sum(1) > 0)
        l_un = F.cross_entropy(il[nbx:], y.to(dev), reduction="sum")
        l_hard = (per[has].sum() + l_un) / max(1, int(has.sum()) + len(y))
    else:
        hard = torch.cat([genus.to(dev) - 1, y.to(dev)])          # mosaics: genus 0 -> -1, ignored
        l_hard = F.cross_entropy(il, hard, ignore_index=-1)
    logp = F.log_softmax(il[nbx:], -1)
    l_kd = -(tp.to(dev) * logp.gather(1, tidx.to(dev))).sum(1).mean()
    l_img = (1 - kd) * l_hard + kd * l_kd
    return l_hard, l_kd, l_img


def _negatives_d051(root):
    """main()'s plant-free / vegetation reads before --negatives-manifest (verbatim)."""
    negm = pd.read_parquet(root / "manifests/negatives.parquet")
    negs_tr = negm[(negm.kind == "plant_free") & (negm.split == "train")].path.to_numpy()
    vegs_tr = negm[(negm.kind == "vegetation") & (negm.split == "train")].path.to_numpy()
    return negs_tr, vegs_tr, negm


# ------------------------------------------------------------------------------------------ helpers
def _jpegs(root: Path, prefix: str, n: int, seed: int = 0) -> list:
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        p = f"{prefix}{k}.jpg"
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(r.integers(0, 255, (120 + 10 * k, 160, 3), dtype=np.uint8)).save(root / p)
        out.append(p)
    return out


def _img_stream(root: Path, n: int = 6, G: int = 30, K: int = 10, cls=ImgSet, **kw):
    r = np.random.default_rng(1)
    paths = np.array(_jpegs(root, "photos/p", n), dtype=object)
    tidx = r.integers(0, G, (n, K)).astype(np.int16)
    tp = r.random((n, K)).astype(np.float16)
    return cls(root, paths, r.integers(0, G, n), tidx, tp, S, 0.2, "jitter", 0.3, **kw)


def _same_sample(a, b) -> bool:
    return all((x == y) if isinstance(x, int) else torch.equal(x, y) for x, y in zip(a, b))


def _soft_targets(g, nbx, G):
    """Boxed-stream soft targets as LiveBoxSet._soft builds them: kind 0 a photo (one genus), 1 a composite (weights by
    area), 2 a plant-free frame (uniform), 3 a composite whose pastes all failed (no target, no box loss)."""
    kind = torch.arange(nbx) % 4
    sidx = torch.randint(0, G, (nbx, K_SOFT), generator=g)
    sw = torch.rand(nbx, K_SOFT, generator=g)
    sw[kind == 0, 1:] = 0
    sw[(kind == 2) | (kind == 3)] = 0
    sidx[sw == 0] = 0
    sw = torch.where(sw.sum(1, keepdim=True) > 0, sw / sw.sum(1, keepdim=True).clamp(min=1e-12), sw)
    return sidx, sw, kind == 2, kind != 3


def _loss_inputs(seed, nbx=12, nimg=20, G=30, K=10):
    g = torch.Generator().manual_seed(seed)
    il = (3 * torch.randn(nbx + nimg, G, generator=g)).requires_grad_(True)
    y = torch.randint(0, G, (nimg,), generator=g)
    tidx = torch.randint(0, G, (nimg, K), generator=g)
    tp = torch.rand(nimg, K, generator=g)
    tp = (tp / tp.sum(1, keepdim=True)).half().float()
    return il, _soft_targets(g, nbx, G), torch.randint(0, G + 1, (nbx,), generator=g), y, tidx, tp


def _with_grad(fn, il, *a, **kw):
    il.grad = None
    out = fn(il, *a, **kw)
    out[2].backward()
    return tuple(x.detach() for x in out) + (il.grad.clone(),)


# ------------------------------------------------------------------------------------------ off = as before
def test_img_stream_samples_and_batches_unchanged_at_zero():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        old = _img_stream(root, cls=_ImgSetD051)
        new = _img_stream(root)
        negs = np.array(_jpegs(root, "negatives/n", 4, seed=5), dtype=object)
        off = ImgNegatives(new, negs, 0.0, "jitter")
        for s in range(10):
            for i in range(len(old)):
                torch.manual_seed(s)
                ref = old[i]
                torch.manual_seed(s)
                a = new[i]
                torch.manual_seed(s)
                b = off[i]
                assert _same_sample(ref, a) and _same_sample(ref, b)
        w = torch.tensor([1.0, 2.0, 0.5, 1.0, 3.0, 1.0])

        def batches(ds):
            torch.manual_seed(7)
            dl = DataLoader(ds, batch_size=4, num_workers=0, drop_last=True,
                            sampler=WeightedRandomSampler(w, 12, replacement=True, generator=torch.Generator().manual_seed(0)))
            return list(dl)
        ref = batches(old)
        for got in (batches(new), batches(off)):
            assert len(got) == len(ref) == 3
            for x, y in zip(ref, got):
                assert all(torch.equal(a, b) for a, b in zip(x, y))


def test_whole_frame_loss_unchanged_without_img_negatives():
    for seed in range(5):
        il, soft, gl, y, tidx, tp = _loss_inputs(seed)
        for kd, nw in ((0.5, 0.5), (0.0, 1.0), (0.8, 0.25)):
            ref = _with_grad(_image_loss_d051, il, 12, soft, y, tidx, tp, kd, nw, True)
            got = _with_grad(whole_frame_loss, il, 12, soft, y, tidx, tp, kd, nw, True)
            assert ref[0] > 0 and ref[1] > 0
            assert all(torch.equal(a, b) for a, b in zip(ref, got))
            ref = _with_grad(_image_loss_d051, il, 12, gl, y, tidx, tp, kd, nw, False)      # mosaic recipe
            got = _with_grad(whole_frame_loss, il, 12, gl, y, tidx, tp, kd, nw, False)
            assert all(torch.equal(a, b) for a, b in zip(ref, got))


# ------------------------------------------------------------------------------------------ on
def test_img_negative_is_the_boxed_streams_plant_free_frame():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        base = _img_stream(root)
        negs = np.array(_jpegs(root, "negatives/n", 5, seed=5), dtype=object)
        items = [(base.paths[0], np.array([[0.1, 0.1, 0.9, 0.9]], np.float32), np.array([3]))]
        boxed = LiveBoxSet(root, items, S, 0.2, "jitter", 0.3, 0.0, 1.0, negs, [], set(), items)  # p_neg 1
        img_neg = ImgNegatives(base, negs, 1.0, "jitter")
        for s in range(20):
            torch.manual_seed(s)
            ref = boxed[0]
            torch.manual_seed(s)
            img, lab, tidx, tp = img_neg[3]
            assert torch.equal(ref[0], img) and len(ref[1]) == 0 and bool(ref[3][2])     # same pixels, uniform target
            assert lab == IMG_NEG_LABEL and tidx.shape == (10,) and tidx.dtype == torch.int64 and not tidx.any()
            assert tp.dtype == torch.float32 and not tp.any()


def test_img_negative_share_and_workers():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        negs = np.array(_jpegs(root, "negatives/n", 3, seed=5), dtype=object)
        ds = ImgNegatives(_img_stream(root), negs, 0.25, "jitter")
        torch.manual_seed(0)
        dl = DataLoader(ds, batch_size=16, num_workers=2, drop_last=True,
                        sampler=WeightedRandomSampler(torch.ones(6), 480, replacement=True, generator=torch.Generator().manual_seed(0)))
        n = k = 0
        for img, y, tidx, tp in dl:
            neg = y == IMG_NEG_LABEL
            assert img.shape == (16, 3, S, S) and img.dtype == torch.uint8
            assert not tidx[neg].any() and not tp[neg].any() and (y[~neg] >= 0).all()
            n, k = n + len(y), k + int(neg.sum())
        assert n == 480 and abs(k / n - 0.25) < 0.06                        # 3.1 sigma at p = 0.25, n = 480


def test_img_negative_costs_what_a_boxed_one_costs():
    """The same logits row as a boxed plant-free frame (A) or as a whole-frame-stream one (B): same l_hard, and B's KD
    is the KD of the photos alone (C); the row gets no gradient from KD."""
    G, K = 30, 10
    for seed in range(5):
        il, (sidx, sw, uni, bl), _, y, tidx, tp = _loss_inputs(seed, nbx=8, nimg=12, G=G, K=K)
        row = 3 * torch.randn(1, G, generator=torch.Generator().manual_seed(100 + seed))
        il = il.detach()
        z1, z0 = torch.zeros(1, K_SOFT, dtype=torch.long), torch.zeros(1, K_SOFT)
        boxed_a = (torch.cat([sidx, z1]), torch.cat([sw, z0]), torch.cat([uni, torch.tensor([True])]),
                   torch.cat([bl, torch.tensor([True])]))
        il_a = torch.cat([il[:8], row, il[8:]])
        il_b = torch.cat([il, row]).requires_grad_(True)
        y_b = torch.cat([y, torch.tensor([IMG_NEG_LABEL])])
        tidx_b, tp_b = torch.cat([tidx, torch.zeros(1, K, dtype=torch.long)]), torch.cat([tp, torch.zeros(1, K)])
        for kd, nw in ((0.5, 0.5), (0.3, 1.0)):
            a = whole_frame_loss(il_a, 9, boxed_a, y, tidx, tp, kd, nw, True)
            b = whole_frame_loss(il_b, 8, (sidx, sw, uni, bl), y_b, tidx_b, tp_b, kd, nw, True)
            c = whole_frame_loss(il, 8, (sidx, sw, uni, bl), y, tidx, tp, kd, nw, True)
            assert torch.allclose(a[0], b[0], rtol=1e-6, atol=1e-6) and torch.allclose(a[2], b[2], rtol=1e-6, atol=1e-6)
            assert torch.allclose(b[1], c[1], rtol=1e-6, atol=1e-7) and torch.equal(a[1], c[1])
            il_b.grad = None
            b[1].backward(retain_graph=True)
            assert not il_b.grad[-1].any()                                   # no teacher on the plant-free frame
            il_b.grad = None
            b[0].backward()
            p = row.softmax(-1)[0]                                           # d(-nw * mean log p)/dz = nw (p - 1/G)
            want = nw * (p - 1.0 / G) / (int((uni | (sw.sum(1) > 0)).sum()) + len(y_b))   # samples with a target
            assert torch.allclose(il_b.grad[-1], want, atol=1e-7)


def test_all_negative_whole_frame_batch_and_mosaic_recipe():
    il, soft, gl, y, tidx, tp = _loss_inputs(0, nimg=4)
    yn = torch.full_like(y, IMG_NEG_LABEL)
    out = whole_frame_loss(il, 12, soft, yn, torch.zeros_like(tidx), torch.zeros_like(tp), 0.5, 0.5, True)
    assert all(torch.isfinite(x) for x in out) and out[1] == 0
    out[2].backward()
    with pytest.raises(ValueError):
        whole_frame_loss(il, 12, gl, yn, tidx, tp, 0.5, 0.5, False)


# ------------------------------------------------------------------------------------------ --negatives-manifest
def _manifests(root: Path):
    (root / "manifests").mkdir()
    rows = []
    for k, (kind, split) in enumerate([("plant_free", "train")] * 5 + [("plant_free", "val")] * 2 + [("plant_free", "test")]
                                      + [("vegetation", "train")] * 3 + [("vegetation", "val")] + [("plant_vg", "train")]):
        rows.append({"path": f"raw/negatives/v1/{k}.jpg", "source": "coco", "kind": kind, "split": split})
    v1 = pd.DataFrame(rows)
    for p in v1.path:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_bytes(b"x")
    v1.to_parquet(root / NEG_EVAL_MANIFEST)
    extra = pd.DataFrame([
        {"path": "raw/negatives/v2/a.jpg", "source": "openimages", "kind": "plant_free", "split": "train"},
        {"path": "raw/negatives/v2/b.jpg", "source": "openimages", "kind": "plant_free", "split": "train"},
        {"path": "raw/negatives/v2/missing.jpg", "source": "openimages", "kind": "plant_free", "split": "train"},
        {"path": "raw/negatives/v1/5.jpg", "source": "coco", "kind": "plant_free", "split": "train"},   # v1 val: a leak
        {"path": "raw/negatives/v2/c.jpg", "source": "openimages", "kind": "vegetation", "split": "train"},
        {"path": "raw/negatives/v2/d.jpg", "source": "openimages", "kind": "plant_free", "split": "val"},
    ])
    for p in ("a", "b", "c", "d"):
        (root / f"raw/negatives/v2/{p}.jpg").parent.mkdir(parents=True, exist_ok=True)
        (root / f"raw/negatives/v2/{p}.jpg").write_bytes(b"x")
    pd.concat([v1[v1.path != "raw/negatives/v1/5.jpg"], extra], ignore_index=True).to_parquet(root / "manifests/negatives_v2.parquet")
    return v1


def test_negatives_manifest():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        v1 = _manifests(root)
        ref = _negatives_d051(root)
        got = negative_frames(root)
        assert got[0].dtype == ref[0].dtype and np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])
        assert got[2].equals(ref[2])
        n2, v2_, ev = negative_frames(root, "manifests/negatives_v2.parquet")
        assert list(n2) == list(ref[0]) + ["raw/negatives/v2/a.jpg", "raw/negatives/v2/b.jpg"]   # leak and missing dropped
        assert list(v2_) == list(ref[1]) + ["raw/negatives/v2/c.jpg"]
        assert ev.equals(v1)                                                  # the yardsticks keep the default manifest


# ------------------------------------------------------------------------------------------ the shares
def test_sample_share():
    assert sample_share(0.15, 32, 0.0, 96) == pytest.approx(0.0375)           # D-046 today
    assert sample_share(0.15, 32, 0.10, 96) == pytest.approx(0.1125)
    assert sample_share(0.0, 32, 0.0, 96) == 0.0


def test_negative_share_counts_distinct_images():
    boxed = [f"b{i}" for i in range(100)]
    whole = [f"b{i}" for i in range(60)] + [f"w{i}" for i in range(740)]     # 60 boxed photos are also whole-frame photos
    sources = {"boxed photos": boxed, "composite plants": boxed[:50], "Open Images plants": [f"o{i}" for i in range(50)],
               "vegetation scenes": np.array([f"v{i}" for i in range(10)], dtype=object), "whole-frame photos": whole}
    negs = [f"n{i}" for i in range(100)] + ["v3"]                            # one frame also listed as a plant source
    s = negative_share(sources, negs, 0.15, 32, 0.1, 96)
    assert s["n_all"] == 100 + 740 + 50 + 10 + 100 and s["n_neg"] == 100 and s["n_plant_free"] == 101
    assert s["images"] == pytest.approx(100 / 1000) and s["samples"] == pytest.approx(0.1125)
    line = share_line(s)
    assert line.startswith("true negatives: 10.00% of training images (100 plant-free train frames / 1,000 distinct")
    assert "boxed photos 100" in line and "whole-frame photos 800" in line and "1 of them also a plant source" in line
    assert line.endswith("11.25% of samples per step ((0.15 x 32 + 0.1 x 96) / 128)")
    assert share_shortfall(s, 0.10) == ""
    short = share_shortfall(s, 0.12)
    assert "needs at least 123 plant-free train frames beside the 900 other images" in short       # 0.12 x 900 / 0.88
    assert "11.25% of the samples per step; 12% needs --img-negatives >= 0.11 at" in short         # (15.36 - 4.8) / 96
    s0 = negative_share(sources, [], 0.15, 32, 0.0, 96)
    assert s0["images"] == 0 and "needs --img-negatives >= 0.0834 at --negatives 0.15 (batch 32+96)" in share_shortfall(s0, 0.10)
    early = share_shortfall({"images": None, "samples": 0.0375, "p_box": 0.15, "batch_box": 32, "batch_img": 96}, 0.1)
    assert early.startswith("plant-free frames are 3.75% of the samples") and "training images" not in early


def _samples(p_box, bb, p_img, bi):
    return {"images": None, "samples": sample_share(p_box, bb, p_img, bi), "p_box": p_box, "batch_box": bb, "batch_img": bi}


BATCHES = ((32, 96), (24, 64), (16, 48), (32, 64), (48, 96), (8, 24), (20, 60), (12, 36), (40, 120), (28, 84))


def test_a_run_exactly_at_the_floor_is_not_short():
    """Review finding (a): 0.12 x 24 + 0.12 x 64 over 88 computes 0.11999999999999998, and the strict test aborted it."""
    assert sample_share(0.12, 24, 0.12, 64) < 0.12                           # the float sum falls just under
    assert share_shortfall(_samples(0.12, 24, 0.12, 64), 0.12) == ""
    for floor in (0.05, 0.1, 0.12, 0.15, 0.2, 0.25):
        for bb, bi in BATCHES:
            assert share_shortfall(_samples(floor, bb, floor, bi), floor) == "", (floor, bb, bi)
    for other in (900, 1, 7, 12_345, 1_750_000):                             # images: k / (k + other) at the floor
        k = frames_needed(0.1, other)
        s = negative_share({"photos": [f"p{i}" for i in range(other)]}, [f"n{i}" for i in range(k)], 0.0, 32, 0.0, 96)
        assert s["n_neg"] == k and "training images" not in share_shortfall(s, 0.1)
    assert share_shortfall(_samples(0.15, 32, 0.0, 96), 0.0375 + SHARE_TOL / 2) == ""
    assert share_shortfall(_samples(0.15, 32, 0.0, 96), 0.0375 + 10 * SHARE_TOL) != ""


def test_the_suggested_value_passes_its_own_check():
    """Review finding (a): every --img-negatives the abort message suggests, parsed back from the message, passes the
    check, and 0.0001 less does not (the suggestion is the smallest on its grid); the same for the frame count."""
    n = 0
    for floor in (0.05, 0.1, 0.12, 0.15, 0.2, 0.25):
        for pb in [i / 100 for i in range(0, 31)]:
            for bb, bi in BATCHES:
                short = share_shortfall(_samples(pb, bb, 0.0, bi), floor)
                if not short:
                    continue
                n += 1
                p = float(short.split("--img-negatives >= ")[1].split(" ")[0])
                assert p == img_negatives_needed(floor, pb, bb, bi) and 0 < p < 1
                assert share_shortfall(_samples(pb, bb, p, bi), floor) == "", (floor, pb, bb, bi, p)
                assert share_shortfall(_samples(pb, bb, round(p - 1e-4, 4), bi), floor) != "", (floor, pb, bb, bi, p)
    assert n > 1000
    for floor in (0.05, 0.1, 0.12, 0.2):
        for other in range(1, 2000, 7):
            k = frames_needed(floor, other)
            assert k / (k + other) >= floor - SHARE_TOL and (k == 0 or (k - 1) / (k - 1 + other) < floor - SHARE_TOL)
    out = share_shortfall(_samples(0.0, 32, 0.0, 96), 0.9)                   # 0.9 x 128 > 96: no share below 1 reaches it
    assert "out of reach of --img-negatives" in out and ">=" not in out
    assert "needs --img-negatives >= 0.1375 at --negatives 0 (batch 24+64)" in share_shortfall(_samples(0.0, 24, 0.0, 64), 0.1)


def _run_main(argv, root):
    from torch import _dynamo
    limit = _dynamo.config.recompile_limit
    try:
        with mock.patch.object(sys, "argv", ["train_live_head", *argv]), mock.patch.dict(os.environ, {"TRANSFERNER_DATA": str(root)}):
            tlh.main()
    finally:
        _dynamo.config.recompile_limit = limit


def test_main_checks_before_reading_data():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)                                                        # empty: any data read fails
        with pytest.raises(SystemExit) as e:
            _run_main(["--preset", "d046", "--min-negative-share", "0.1"], root)
        assert "--img-negatives >= 0.0834" in str(e.value.code) and "not training" in str(e.value.code)
        for bad in (["--img-negatives", "0.1"], ["--preset", "d046", "--img-negatives", "1.0"]):
            with pytest.raises(SystemExit) as e:                             # no live recipe / not a share
                _run_main(bad, root)
            assert e.value.code == 2
        with pytest.raises(FileNotFoundError):                               # the share passes: on to the init checkpoint
            _run_main(["--preset", "d046", "--img-negatives", "0.1", "--min-negative-share", "0.1"], root)
        with pytest.raises(FileNotFoundError):                               # off by default
            _run_main(["--preset", "d046"], root)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
