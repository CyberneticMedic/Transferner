"""D-051 part negatives (train_live_head --part-negatives) and the box_rules compare subcommand, on synthetic inputs
(run: python tests/test_part_negatives.py; CPU, no data):
  - at --part-negatives 0 the SSD loss, its gradients and the boxed-stream samples are those of the code before
    D-051 (frozen copies below), and a flag that is present but off changes nothing;
  - a part-sized anchor inside a large whole-plant target becomes minable only with the flag, while a plant-sized
    anchor, a positive, and an anchor also inside an unflagged box stay as they were;
  - the whole-plant flag follows its box through the crop and flip (as D-049's ignore boxes do), only the real-photo
    stream sets it, and load_items aligns it with the item's boxes;
  - compare_checkpoints of a set against itself gives zero differences."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.detection._utils import BoxCoder
from torchvision.ops import box_iou

from transferner.eval.box_rules import BoxTuning, EvalSet, compare_checkpoints, compare_report
from transferner.train.train_detector import BoxSet, field_degrade, load_items, ssd_loss_batched, white_balance
from transferner.train.train_live_head import LiveBoxSet, collate_live, whole_cutouts

S = 448


# ------------------------------------------------------------------------------------------ frozen pre-D-051 code
def _ssd_loss_batched_d049(model, out, anchors0, targets, iou_thresh=0.5, neg_floor=0, inside_ignore=0.0):
    """train_detector.ssd_loss_batched as it was before D-051 (verbatim body)."""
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
    best_v, matched = iou.max(1)
    matched = matched.masked_fill(best_v < iou_thresh, -1)
    best_a = iou.argmax(2)
    bi, gi = valid.nonzero(as_tuple=True)
    matched[bi, best_a[bi, gi]] = gi
    fg = matched >= 0
    n_fg = int(fg.sum())
    m = matched.clamp(min=0)
    fb, fa = fg.nonzero(as_tuple=True)
    target = model.box_coder.encode_single(gt[fb, m[fb, fa]], anchors0[fa])
    bbox = F.smooth_l1_loss(reg[fb, fa], target, reduction="sum")
    cls_t = torch.where(fg, lab.gather(1, m), 0)
    agn = cls_t < 0
    cls = F.cross_entropy(logits.view(-1, C), cls_t.clamp(min=0).view(-1), reduction="none").view(B, A)
    if agn.any():
        cls = torch.where(agn, torch.logsumexp(logits, -1) - torch.logsumexp(logits[..., 1:], -1), cls)
    n_neg = model.neg_to_pos_ratio * fg.sum(1, keepdim=True)
    if neg_floor:
        n_neg = n_neg.clamp(min=neg_floor)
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
        blocked = blocked | (ioa.amax(1) >= inside_ignore)
    off = torch.tensor([not t.get("box_loss", True) for t in targets], device=anchors0.device)
    if off.any():
        n_neg = n_neg.masked_fill(off[:, None], 0)
    neg = cls.detach().masked_fill(blocked, -float("inf"))
    _, idx = neg.sort(1, descending=True)
    hard = (idx.sort(1)[1] < n_neg) & ~blocked
    N = max(1, n_fg)
    return bbox / N, (cls[fg].sum() + cls[hard].sum()) / N


def _sample_d049(ds: BoxSet, i):
    """BoxSet.sample as it was before D-051 (verbatim body)."""
    path, frac, lab = ds.items[i]
    img = decode_image(str(ds.root / path), mode=ImageReadMode.RGB)
    h, w = img.shape[-2:]
    ig = ds.ignore.get(path)
    n_ig = 0 if ig is None else len(ig)
    allf = np.concatenate([frac, ig]).astype(np.float32) if n_ig else frac
    alll = np.concatenate([lab, np.zeros(n_ig, lab.dtype)]) if n_ig else lab
    boxes = tv_tensors.BoundingBoxes(torch.tensor(allf) * torch.tensor([w, h, w, h]), format="XYXY", canvas_size=(h, w))
    img, tgt = ds.tf(tv_tensors.Image(img), {"boxes": boxes, "labels": torch.as_tensor(alll)})
    img = img.as_subclass(torch.Tensor)
    if ds.train:
        if ds.wb_p and float(torch.rand(())) < ds.wb_p:
            img = white_balance(img)
        img = field_degrade(img, ds.size, ds.low_light_p)
    b, l = tgt["boxes"].as_subclass(torch.Tensor).float(), tgt["labels"].long()
    m = l == 0
    return img, b[~m], l[~m], int(lab[0]), b[m]


# ------------------------------------------------------------------------------------------ helpers
MODEL = SimpleNamespace(box_coder=BoxCoder(weights=(10.0, 10.0, 5.0, 5.0)), neg_to_pos_ratio=3)


def _boxes(r, n, lo=8, hi=300):
    xy = r.uniform(0, S - lo, (n, 2))
    wh = r.uniform(lo, hi, (n, 2))
    return torch.tensor(np.c_[xy, np.minimum(xy + wh, S)], dtype=torch.float32)


def _random_batch(seed, B=8, A=700, C=11):
    r = np.random.default_rng(seed)
    anchors = torch.cat([_boxes(r, A // 2, 10, 80), _boxes(r, A - A // 2, 60, 440)])
    targets = []
    for i in range(B):
        n = int(r.integers(0, 6)) if i else 0                                # image 0: no boxes (a plant-free frame)
        big = torch.tensor([[20.0, 20.0, 430.0, 430.0]]) if n and i % 2 else torch.zeros(0, 4)
        bx = torch.cat([big, _boxes(r, n - len(big), 20, 200)]) if n else torch.zeros(0, 4)
        lab = torch.tensor(r.integers(1, C, len(bx)), dtype=torch.long)
        if i == 3 and len(bx):
            lab[:] = -1                                                       # Open Images: class-agnostic positives
        t = {"boxes": bx, "labels": lab, "box_loss": i != 5, "negatives": i != 6,
             "ignore": _boxes(r, 2, 20, 120) if i in (2, 4) else None,
             "whole": torch.tensor(r.random(len(bx)) < 0.7) if len(bx) else None}
        targets.append(t)
    reg = torch.randn(B, A, 4, requires_grad=True)
    logits = torch.randn(B, A, C, requires_grad=True)
    return anchors, targets, reg, logits


def _loss_and_grads(fn, anchors, targets, reg, logits, **kw):
    reg.grad = logits.grad = None
    lb, lc = fn(MODEL, {"bbox_regression": reg, "cls_logits": logits}, anchors, targets, **kw)
    (lb + lc).backward()
    return lb.detach(), lc.detach(), reg.grad.clone(), logits.grad.clone()


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _photos(root: Path, n=4):
    r = np.random.default_rng(0)
    paths = []
    for k in range(n):
        p = f"p{k}.jpg"
        Image.fromarray(r.integers(0, 255, (300 + 20 * k, 400, 3), dtype=np.uint8)).save(root / p)
        paths.append(p)
    return paths


# ------------------------------------------------------------------------------------------ the loss
def test_loss_is_unchanged_when_off():
    for seed in range(4):
        anchors, targets, reg, logits = _random_batch(seed)
        no_flags = [{**t, "whole": None} for t in targets]
        all_false = [{**t, "whole": None if t["whole"] is None else torch.zeros_like(t["whole"])} for t in targets]
        for kw in (dict(), dict(inside_ignore=0.5), dict(inside_ignore=0.5, neg_floor=32), dict(neg_floor=8)):
            ref = _loss_and_grads(_ssd_loss_batched_d049, anchors, no_flags, reg, logits, **kw)
            assert ref[1] > 0
            assert _same(ref, _loss_and_grads(ssd_loss_batched, anchors, no_flags, reg, logits, **kw))
            # the flag at 0 is off even with flagged boxes; at 0.3 nothing changes without a flagged box
            assert _same(ref, _loss_and_grads(ssd_loss_batched, anchors, targets, reg, logits, part_negatives=0.0, **kw))
            assert _same(ref, _loss_and_grads(ssd_loss_batched, anchors, no_flags, reg, logits, part_negatives=0.3, **kw))
            assert _same(ref, _loss_and_grads(ssd_loss_batched, anchors, all_false, reg, logits, part_negatives=0.3, **kw))
            if not kw.get("inside_ignore"):                                    # part negatives refine inside_ignore only
                assert _same(ref, _loss_and_grads(ssd_loss_batched, anchors, targets, reg, logits, part_negatives=0.3, **kw))


def test_flag_only_unblocks_more_anchors():
    for seed in range(4):
        anchors, targets, reg, logits = _random_batch(seed)
        s0, s1 = {}, {}
        out = {"bbox_regression": reg, "cls_logits": logits}
        ssd_loss_batched(MODEL, out, anchors, targets, inside_ignore=0.5, neg_floor=32, stats=s0)
        lb, _ = ssd_loss_batched(MODEL, out, anchors, targets, inside_ignore=0.5, neg_floor=32, part_negatives=0.3, stats=s1)
        assert (s1["blocked"] <= s0["blocked"]).all()                         # never blocks an anchor it did not block
        ref_b, _ = _ssd_loss_batched_d049(MODEL, out, anchors, targets, inside_ignore=0.5, neg_floor=32)
        assert torch.equal(lb, ref_b)                                         # positives and their box loss untouched


def test_part_anchor_inside_a_whole_plant_is_minable_only_with_the_flag():
    plant = [24.0, 24.0, 424.0, 424.0]                   # 80% of the frame, a whole-plant target
    part_gt = [250.0, 250.0, 370.0, 370.0]               # an unflagged (part) target inside it
    anchors = torch.tensor([
        [100.0, 100.0, 160.0, 160.0],                    # 0: a leaf-sized anchor inside the plant (2% of its area)
        [40.0, 40.0, 300.0, 300.0],                      # 1: inside, 42% of the plant's area, IoU 0.42 (not positive)
        [30.0, 30.0, 420.0, 420.0],                      # 2: the plant's positive
        [430.0, 0.0, 448.0, 20.0],                       # 3: outside every box
        [260.0, 260.0, 300.0, 300.0],                    # 4: leaf-sized, inside the plant AND inside the unflagged target
        [250.0, 250.0, 370.0, 370.0],                    # 5: the unflagged target's positive
        [24.0, 24.0, 130.0, 300.0],                      # 6: inside the plant, 18% of its area
    ])
    A = len(anchors)
    tg = {"boxes": torch.tensor([plant, part_gt]), "labels": torch.tensor([3, 4]), "whole": torch.tensor([True, False])}
    out = {"bbox_regression": torch.zeros(1, A, 4), "cls_logits": torch.randn(1, A, 6)}

    def blocked(targets, **kw):
        st = {}
        ssd_loss_batched(MODEL, out, anchors, targets, neg_floor=A, stats=st, **kw)
        return st["blocked"][0].tolist(), st["hard"][0].tolist()

    off, _ = blocked([tg], inside_ignore=0.5)
    assert off == [True, True, True, False, True, True, True]
    on, hard = blocked([tg], inside_ignore=0.5, part_negatives=0.3)
    assert on == [False, True, True, False, True, True, False]               # 0 and 6 become minable, 1/2/4/5 do not
    assert hard[0] and hard[6] and not hard[1]                               # and are mined (the floor covers all)
    assert blocked([tg], inside_ignore=0.5, part_negatives=0.1)[0] == [False, True, True, False, True, True, True]
    assert blocked([{**tg, "whole": torch.tensor([False, False])}], inside_ignore=0.5, part_negatives=0.3)[0] == off
    assert blocked([{**tg, "whole": None}], inside_ignore=0.5, part_negatives=0.3)[0] == off
    assert blocked([tg], inside_ignore=0.5, part_negatives=0.0)[0] == off
    assert blocked([tg], part_negatives=0.3)[0] == [False, False, True, False, False, True, False]  # no inside_ignore
    st = {}
    ssd_loss_batched(MODEL, out, anchors, [{**tg, "box_loss": False}], inside_ignore=0.5, part_negatives=0.3, stats=st,
                     neg_floor=A)
    assert not st["hard"].any()                                              # box_loss off: still nothing mined


# ------------------------------------------------------------------------------------------ the boxed stream
def _items(paths):
    frac = [np.array([[0.05, 0.05, 0.95, 0.95], [0.1, 0.6, 0.5, 0.9], [0.6, 0.1, 0.8, 0.3]], np.float32),
            np.array([[0.2, 0.2, 0.9, 0.8]], np.float32),
            np.array([[0.0, 0.0, 0.3, 0.3], [0.4, 0.4, 1.0, 1.0]], np.float32),
            np.array([[0.1, 0.1, 0.6, 0.9], [0.5, 0.2, 0.7, 0.4]], np.float32)]
    labs = [np.array([3, 4, 5]), np.array([7]), np.array([2, 9]), np.array([6, 8])]
    return [(p, f, l) for p, f, l in zip(paths, frac, labs)]


WHOLE_LABELS = {3, 5, 7, 2, 6}                           # by box label: the whole-plant targets of _items


def _whole_of(items):
    return {p: np.isin(l, list(WHOLE_LABELS)) for p, _, l in items}


def test_boxset_samples_are_unchanged_and_flags_follow_their_boxes():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items = _items(_photos(root))
        ign = {items[0][0]: np.array([[0.6, 0.6, 0.7, 0.7]], np.float32)}
        for train in (False, True):
            old = BoxSet(root, items, S, train, 0.2, "jitter", wb_p=0.3, ignore=ign)
            new = BoxSet(root, items, S, train, 0.2, "jitter", wb_p=0.3, ignore=ign, whole=_whole_of(items))
            for s in range(12):
                for i in range(len(items)):
                    torch.manual_seed(s)
                    ref = _sample_d049(old, i)
                    torch.manual_seed(s)
                    a = old.sample(i)
                    torch.manual_seed(s)
                    b = new.sample_whole(i)
                    for x, y, z in zip(ref, a, b[:5]):
                        assert (x == y == z) if isinstance(x, int) else (torch.equal(x, y) and torch.equal(x, z))
                    l, wh = b[2], b[5]
                    assert len(wh) == len(l) and torch.equal(wh, torch.tensor(np.isin(l.numpy(), list(WHOLE_LABELS))))
                    torch.manual_seed(s)
                    assert not old.sample_whole(i)[5].any()


def test_live_stream_sets_the_flag_only_on_large_whole_plants_of_the_real_stream():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items = _items(_photos(root))
        kw = dict(root=root, items=items, size=S, low_light_p=0.2, photo="jitter", wb_p=0.3, p_comp=0.0, p_neg=0.0,
                  negs=[], vegs=[], fallback_off={items[1][0]}, comp_items=items)
        whole = {p: w for p, w in _whole_of(items).items() if p != items[3][0]}  # photo 3: as a scene, not listed
        old = LiveBoxSet(**kw)
        new = LiveBoxSet(**kw, whole=whole)
        n_flag = 0
        for s in range(15):
            for i in range(len(items)):
                torch.manual_seed(s)
                a = old[i]
                torch.manual_seed(s)
                b = new[i]
                for x, y in zip(a[:3], b[:3]):
                    assert torch.equal(x, y)
                assert all(torch.equal(x, y) for x, y in zip(a[3], b[3]))
                assert torch.equal(a[4][0], b[4][0]) and a[4][1] == b[4][1] and len(a[4][2]) == 0
                wh, bx, lab = b[4][2], b[1], b[2]
                if i in (1, 3) or not len(wh):                                # fallback off / not listed: no flags
                    assert i not in (1, 3) or len(wh) == 0
                    continue
                area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
                want = torch.tensor(np.isin(lab.numpy(), list(WHOLE_LABELS))) & (area >= 0.3 * S * S)
                assert torch.equal(wh, want)
                n_flag += int(wh.sum())
        assert n_flag > 10
        scene = LiveBoxSet(**{**kw, "p_scene": 1.0, "scene_items": items}, whole=whole)
        for s in range(5):
            torch.manual_seed(s)
            assert len(scene[0][4][2]) == 0                                    # the scene stream keeps today's rule
        torch.manual_seed(0)
        batch = collate_live([new[i] for i in range(len(items))])
        assert len(batch[4]) == 3 and len(batch[4][2]) == len(items)


def test_synthetic_batch_loss_is_unchanged_when_off():
    """A batch through LiveBoxSet and collate_live, then the loss: the D-049 loss on the old samples equals the new
    loss at --part-negatives 0 on the new samples (the flags present), and differs once the flag is on."""
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items = _items(_photos(root))
        kw = dict(root=root, items=items, size=S, low_light_p=0.2, photo="jitter", wb_p=0.3, p_comp=0.0, p_neg=0.0,
                  negs=[], vegs=[], fallback_off=set(), comp_items=items)
        old, new = LiveBoxSet(**kw), LiveBoxSet(**kw, whole=_whole_of(items))
        torch.manual_seed(3)
        a = collate_live([old[i % len(items)] for i in range(8)])
        torch.manual_seed(3)
        b = collate_live([new[i % len(items)] for i in range(8)])
        assert torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1] + a[2], b[1] + b[2]))
        assert any(w.any() for w in b[4][2])
        r = np.random.default_rng(0)
        anchors = torch.cat([_boxes(r, 400, 10, 80), _boxes(r, 300, 60, 440)])
        reg = torch.randn(8, len(anchors), 4, requires_grad=True)
        logits = torch.randn(8, len(anchors), 12, requires_grad=True)

        def tg(batch, flags):
            return [{"boxes": bx, "labels": l, "box_loss": True, "negatives": True, "ignore": g if len(g) else None,
                     "whole": (w if flags and len(w) and w.any() else None)}
                    for bx, l, g, w in zip(batch[1], batch[2], batch[4][0], batch[4][2])]
        ref = _loss_and_grads(_ssd_loss_batched_d049, anchors, tg(a, False), reg, logits, inside_ignore=0.5, neg_floor=32)
        assert _same(ref, _loss_and_grads(ssd_loss_batched, anchors, tg(b, True), reg, logits, inside_ignore=0.5,
                                          neg_floor=32, part_negatives=0.0))
        on = _loss_and_grads(ssd_loss_batched, anchors, tg(b, True), reg, logits, inside_ignore=0.5, neg_floor=32,
                             part_negatives=0.3)
        assert torch.equal(ref[0], on[0]) and not torch.equal(ref[1], on[1])


def test_load_items_whole_flags_align_with_the_boxes():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / "manifests").mkdir()
        rows = [  # uuid, split, genus, x0, y0, x1, y1, prompt, fallback
            ("u2", "train", "Acer", 0.1, 0.1, 0.9, 0.9, "a tree", False),
            ("u2", "train", "Acer", 0.3, 0.3, 0.4, 0.4, "a leaf", False),       # nested: drop_nested removes it
            ("u2", "train", "Acer", 0.8, 0.0, 1.0, 0.5, "a leaf", False),       # straddling: kept, a part
            ("u1", "train", "Rosa", 0.0, 0.0, 0.5, 0.5, "a flower", False),
            ("u1", "train", "Rosa", 0.5, 0.5, 1.0, 1.0, "a wildflower", False),
            ("u3", "train", "Poa", 0.0, 0.0, 1.0, 1.0, "full_frame", True),
            ("u4", "val", "Rosa", 0.2, 0.2, 0.7, 0.7, "a shrub", False),
        ]
        bx = pd.DataFrame(rows, columns=["uuid", "split", "genus", "x0", "y0", "x1", "y1", "prompt", "fallback"])
        bx["family"] = bx.genus.map({"Acer": "Sapindaceae", "Rosa": "Rosaceae", "Poa": "Poaceae"})
        bx.to_parquet(root / "manifests/boxes.parquet")
        pd.DataFrame({"uuid": ["u1", "u2", "u3", "u4"], "path": ["a/1.jpg", "a/2.jpg", "a/3.jpg", "a/4.jpg"]}).to_parquet(
            root / "manifests/images.parquet")
        whole = {}
        g, _, _, splits = load_items(root, "manifests/boxes.parquet", "keep", 0, 0, whole=whole)
        g2, _, _, splits2 = load_items(root, "manifests/boxes.parquet", "keep", 0, 0)
        assert g == g2 and all(np.array_equal(a[1], b[1]) for k in splits for a, b in zip(splits[k], splits2[k]))
        assert set(whole) == {"a/1.jpg", "a/2.jpg", "a/3.jpg", "a/4.jpg"}
        prompt = {(r[0], r[3], r[4]): (r[7], r[8]) for r in rows}
        uuid = {"a/1.jpg": "u1", "a/2.jpg": "u2", "a/3.jpg": "u3", "a/4.jpg": "u4"}
        n = 0
        for items in splits.values():
            for p, frac, _ in items:
                assert len(whole[p]) == len(frac)
                for f, w in zip(frac, whole[p]):
                    pr, fb = prompt[(uuid[p], round(float(f[0]), 6), round(float(f[1]), 6))]
                    assert w == (pr in ("a tree", "a wildflower", "a shrub") and not fb)
                    n += 1
        assert n == 6                                                          # the nested leaf is gone


# ------------------------------------------------------------------------------------------ compare
def _evalset(seed, n=40):
    r = np.random.default_rng(seed)
    gi = np.repeat(np.arange(n), r.integers(1, 3, n))
    xy = r.uniform(0, 300, (len(gi), 2))
    gb = np.c_[xy, np.minimum(xy + r.uniform(30, 300, (len(gi), 2)), S)].astype(np.float32)
    pr = r.choice(["a plant", "a leaf", "a wildflower", "a tree"], len(gi))
    di = np.r_[gi, r.integers(0, n, 3 * n)]
    xy2 = r.uniform(0, 380, (3 * n, 2))
    db = np.r_[gb + r.normal(0, 8, gb.shape), np.c_[xy2, xy2 + r.uniform(10, 60, (3 * n, 2))]].clip(0, S).astype(np.float32)
    ds = r.uniform(0.05, 1, len(di)).astype(np.float32)
    ig_img = r.integers(0, n, 5)
    ig = r.uniform(0, 380, (5, 2))
    return EvalSet("s", n, dict(img=di, score=ds, box=db), gi, gb, pr, ig_img, np.c_[ig, ig + 50].astype(np.float32),
                   r.random(n) > 0.1)


def test_compare_a_set_against_itself_is_zero():
    A = _evalset(0)
    oi = _evalset(1)
    oi.gt_prompt = None
    df = compare_checkpoints({"s": A, "oi": oi}, {"s": _evalset(0), "oi": oi}, BoxTuning(), 0.25, 50, log=lambda *_: None)
    d = df[[c for c in df.columns if c.startswith("d_")]].fillna(0).to_numpy()
    assert len(df) == 4 and np.abs(d).max() == 0
    s = df[(df.set == "s") & (df.arm == "B")].iloc[0]
    assert s.y1_hits > 0 and s.y2_hits > 0 and s.y2_targets_lt10 >= 0 and "d_y2_false_rect_per_photo" in df
    # Y2a ('a wildflower' ambiguous): its own targets by stratum, per-photo rate and intervals, all zero here
    assert 0 < s.y2a_targets < s.y2_targets and s.y2a_targets_lt25 == s.y2a_targets_lt10 + s.y2a_targets_10to25
    assert s.y2a_false_rect_per_photo == s.y2a_false_rect / s.photos and s.d_y2a_false_rect_per_photo_hi == 0
    rep = compare_report(df)
    line = next(x for x in rep.splitlines() if "whole-plant hits (Y2a), < 25%" in x)
    assert f"/{int(s.y2a_targets_lt25):,}" in line and line.endswith("+0 [+0, +0]")
    assert np.isnan(df[(df.set == "oi") & (df.arm == "B")].iloc[0].y2_hits)    # Open Images: Y1 only
    # B with every detection of the first ten photos removed: fewer hits, B - A < 0 with an interval
    B = _evalset(0)
    keep = B.det["img"] >= 10
    B = EvalSet("s", B.n, {k: v[keep] for k, v in B.det.items()}, B.gt_img, B.gt_box, B.gt_prompt, B.ign_img, B.ign_box,
                B.gate)
    df = compare_checkpoints({"s": A}, {"s": B}, BoxTuning(), 0.25, 200, log=lambda *_: None)
    b = df[df.arm == "B"].iloc[0]
    assert b.d_y1_hits < 0 and b.d_y1_hits_hi <= 0 and b.d_y1_ap < 0 and b.d_y2_hits <= 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")


# ------------------------------------------------------------------------------------------ D-053 part ignore
PART_LABELS = {4, 9, 8}                                  # by box label: the part-prompt boxes of _items


def test_part_ignore_moves_only_small_part_boxes_to_the_ignore_boxes():
    """--part-ignore-below F: a part box covering under F of the view after the crop leaves the targets and joins the
    ignore boxes; whole-plant boxes of any size stay targets; at F = 0 the samples are today's, bit for bit."""
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        items = _items(_photos(root))
        ign = {items[0][0]: np.array([[0.6, 0.6, 0.7, 0.7]], np.float32)}
        part = {p: np.isin(l, list(PART_LABELS)) for p, _, l in items}
        F_ = 0.15
        moved = kept_small_whole = 0
        for train in (False, True):
            base = BoxSet(root, items, S, train, 0.2, "jitter", wb_p=0.3, ignore=ign, whole=_whole_of(items))
            off = BoxSet(root, items, S, train, 0.2, "jitter", wb_p=0.3, ignore=ign, whole=_whole_of(items), part=part)
            on = BoxSet(root, items, S, train, 0.2, "jitter", wb_p=0.3, ignore=ign, whole=_whole_of(items), part=part,
                        part_ignore=F_)
            for s in range(12):
                for i in range(len(items)):
                    torch.manual_seed(s)
                    ref = base.sample_whole(i)
                    torch.manual_seed(s)
                    a = off.sample_whole(i)
                    torch.manual_seed(s)
                    b = on.sample_whole(i)
                    for x, y in zip(ref, a):
                        assert (x == y) if isinstance(x, int) else torch.equal(x, y)
                    assert torch.equal(ref[0], b[0]) and ref[3] == b[3]
                    bx, lab = ref[1], ref[2]
                    small = torch.tensor(np.isin(lab.numpy(), list(PART_LABELS))) & (
                        (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) < F_ * S * S)
                    assert torch.equal(b[1], bx[~small]) and torch.equal(b[2], lab[~small]) and torch.equal(b[5], ref[5][~small])
                    assert torch.equal(b[4], torch.cat([bx[small], ref[4]]))
                    moved += int(small.sum())
                    kept_small_whole += int((~torch.tensor(np.isin(lab.numpy(), list(PART_LABELS)))
                                             & ((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]) < F_ * S * S)).sum())
        assert moved > 0 and kept_small_whole > 0


def test_part_ignore_reaches_both_real_streams_and_an_emptied_scene_view_mines_nothing():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        paths = _photos(root, 5)
        items = _items(paths[:4]) + [(paths[4], np.array([[0.2, 0.2, 0.5, 0.5]], np.float32), np.array([4]))]  # parts only
        part = {p: np.isin(l, list(PART_LABELS)) for p, _, l in items}
        kw = dict(root=root, items=items, size=S, low_light_p=0.2, photo="jitter", wb_p=0.3, p_comp=0.0, p_neg=0.0,
                  negs=[], vegs=[], fallback_off=set(), comp_items=items)
        for p_scene in (0.0, 1.0):
            k2 = {**kw, "p_scene": p_scene, "scene_items": items}
            old, off, on = LiveBoxSet(**k2), LiveBoxSet(**k2, part=part), LiveBoxSet(**k2, part=part, part_ignore=1.01)
            emptied = 0
            for s in range(10):
                for i in range(len(items)):
                    torch.manual_seed(s)
                    a = old[i]
                    torch.manual_seed(s)
                    b = off[i]
                    torch.manual_seed(s)
                    c = on[i]
                    assert all(torch.equal(x, y) for x, y in zip(a[:3], b[:3])) and a[4][1] == b[4][1]
                    assert torch.equal(a[0], c[0])
                    assert not np.isin(c[2].numpy(), list(PART_LABELS)).any()          # every part box left the targets
                    assert len(c[4][0]) == len(a[4][0]) + int(np.isin(a[2].numpy(), list(PART_LABELS)).sum())
                    if p_scene and len(c[1]) == 0:
                        assert c[4][1] is False
                        emptied += 1
                    elif len(c[1]):
                        assert c[4][1] is True
            assert (emptied > 0) == bool(p_scene)                    # the parts-only photo, drawn as a scene


def test_whole_cutouts_takes_the_first_whole_plant_box_and_drops_parts_only_photos():
    items = _items([f"p{k}.jpg" for k in range(4)]) + [("q.jpg", np.array([[0.2, 0.2, 0.5, 0.5]], np.float32), np.array([4]))]
    part = {p: np.isin(l, list(PART_LABELS)) for p, _, l in items[:4] + items[4:]}
    part.pop("p1.jpg")                                                   # no flags (a candid photo): kept as is
    out = whole_cutouts(items, part)
    assert [o[0] for o in out] == ["p0.jpg", "p1.jpg", "p2.jpg", "p3.jpg"]
    assert out[0][2].tolist() == [3] and np.array_equal(out[0][1], items[0][1][:1])
    assert out[1][0] == "p1.jpg" and out[1][1] is items[1][1] and out[1][2] is items[1][2]
    assert out[2][2].tolist() == [2] and out[3][2].tolist() == [6]      # p3: label 6 (whole) comes first anyway
    q = [("r.jpg", np.array([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.9, 0.9]], np.float32), np.array([8, 5]))]
    o = whole_cutouts(q, {"r.jpg": np.array([True, False])})
    assert o[0][2].tolist() == [5] and np.array_equal(o[0][1], q[0][1][1:2])
