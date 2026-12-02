"""D-053 mining options (train_live_head --mine-protect, --neg-floor-empty-only, --no-comp-negatives), on synthetic
inputs (CPU, no data):
  - at their defaults the SSD loss and its gradients are the pre-D-051 frozen copy's (and with part negatives on,
    today's), so runs without the flags are unchanged;
  - an anchor next to a small plant (IoU 0.3-0.5, not half inside it) is mined today and protected with the flag;
    a part-sized anchor that --part-negatives makes minable stays minable;
  - the negative floor applies to every image today and only to images without a positive with the flag;
  - composites carry negatives=False with --no-comp-negatives and are otherwise the same samples."""
import tempfile
from pathlib import Path

import torch
from torchvision.ops import box_iou

from test_part_negatives import (MODEL, S, _items, _loss_and_grads, _photos, _random_batch, _same,
                                 _ssd_loss_batched_d049)
from transferner.train.train_detector import ssd_loss_batched
from transferner.train.train_live_head import LiveBoxSet

C = 5


def _mined(anchors, targets, logits, **kw):
    st = {}
    reg = torch.zeros(len(targets), len(anchors), 4)
    ssd_loss_batched(MODEL, {"bbox_regression": reg, "cls_logits": logits}, anchors, targets, stats=st, **kw)
    return st["hard"], st["n_neg"]


def test_defaults_are_unchanged():
    for seed in range(4):
        anchors, targets, reg, logits = _random_batch(seed)
        no_flags = [{**t, "whole": None} for t in targets]
        for kw in (dict(), dict(inside_ignore=0.5, neg_floor=32), dict(neg_floor=8)):
            ref = _loss_and_grads(_ssd_loss_batched_d049, anchors, no_flags, reg, logits, **kw)
            new = _loss_and_grads(ssd_loss_batched, anchors, no_flags, reg, logits, **kw, mine_protect=0.0,
                                  neg_floor_empty=False)
            assert _same(ref, new)
        kw = dict(inside_ignore=0.5, neg_floor=32, part_negatives=0.3)
        ref = _loss_and_grads(ssd_loss_batched, anchors, targets, reg, logits, **kw)
        new = _loss_and_grads(ssd_loss_batched, anchors, targets, reg, logits, **kw, mine_protect=0.0)
        assert _same(ref, new)


def _small_plant_case():
    """One 30 px plant; anchor 0 is its best match (a 45 px square on it), anchor 1 the neighbour one stride (16 px)
    over (IoU 0.29 with the plant; it holds 73% of the plant, but only 33% of it lies inside the plant, so
    inside_ignore does not block it), anchors 2-9 far away. The neighbour has
    the highest objectness of all unmatched anchors, so it is the first hard negative."""
    a = [[92.0, 92.0, 137.0, 137.0], [108.0, 92.0, 153.0, 137.0]] + [[300.0 + 10 * k, 300.0, 345.0 + 10 * k, 345.0] for k in range(8)]
    anchors = torch.tensor(a)
    targets = [{"boxes": torch.tensor([[100.0, 100.0, 130.0, 130.0]]), "labels": torch.tensor([1])}]
    logits = torch.zeros(1, len(a), C)
    logits[0, :, 0] = 2.0                                  # background
    logits[0, 1, 0] = -3.0                                 # the neighbour looks most like a plant
    return anchors, targets, logits


def test_small_plant_neighbour_is_mined_today_and_protected_with_the_flag():
    anchors, targets, logits = _small_plant_case()
    hard, _ = _mined(anchors, targets, logits, inside_ignore=0.5)
    assert bool(hard[0, 1]), "today: the neighbour is a hard negative"
    hard, n_neg = _mined(anchors, targets, logits, inside_ignore=0.5, mine_protect=0.3)
    assert not bool(hard[0, 1]) and not bool(hard[0, 0])
    assert int(hard.sum()) == int(n_neg[0, 0]) == 3        # the 3 negatives come from elsewhere


def test_an_anchor_holding_half_a_tiny_plant_is_protected():
    anchors = torch.tensor([[100.0, 100.0, 145.0, 145.0], [80.0, 100.0, 125.0, 145.0], [300.0, 300.0, 345.0, 345.0],
                            [350.0, 350.0, 395.0, 395.0], [10.0, 10.0, 55.0, 55.0], [10.0, 300.0, 55.0, 345.0]])
    targets = [{"boxes": torch.tensor([[112.0, 112.0, 124.0, 124.0]]), "labels": torch.tensor([1])}]   # 12 px
    logits = torch.zeros(1, len(anchors), C)
    logits[0, :, 0] = 2.0
    logits[0, 1, 0] = -3.0
    # anchor 1 holds the whole 12 px plant (IoU 0.07): mined today, protected with any threshold
    assert bool(_mined(anchors, targets, logits)[0][0, 1])
    assert not bool(_mined(anchors, targets, logits, mine_protect=0.4)[0][0, 1])


def test_mine_protect_px_keeps_enclosing_anchors_minable():
    """The m1 flaw: without mine_protect_px the whole-frame anchor around a large plant (IoU 0.45, holds all of it)
    is never mined; with it only anchors around small plants, of their own scale, are protected."""
    anchors = torch.tensor([[0.0, 0.0, 448.0, 448.0], [74.0, 74.0, 374.0, 374.0], [10.0, 10.0, 55.0, 55.0],
                            [300.0, 300.0, 345.0, 345.0], [380.0, 10.0, 425.0, 55.0], [10.0, 380.0, 55.0, 425.0]])
    big = {"boxes": torch.tensor([[74.0, 74.0, 374.0, 374.0]]), "labels": torch.tensor([1])}     # 300 px plant
    logits = torch.zeros(1, len(anchors), C)
    logits[0, :, 0] = 2.0
    logits[0, 0, 0] = -3.0                                     # the whole-frame anchor looks most like a plant
    assert not bool(_mined(anchors, [big], logits, mine_protect=0.3)[0][0, 0])                 # m1: protected
    assert bool(_mined(anchors, [big], logits, mine_protect=0.3, mine_protect_px=64)[0][0, 0])  # fixed: minable
    assert bool(_mined(anchors, [big], logits)[0][0, 0])                                        # as before D-053
    tiny = {"boxes": torch.tensor([[300.0, 300.0, 330.0, 330.0]]), "labels": torch.tensor([1])}  # 30 px plant
    hard = _mined(anchors, [tiny], logits, mine_protect=0.3, mine_protect_px=64)[0]
    assert bool(hard[0, 0])                                    # whole frame (> 16 x its area) stays minable
    assert not bool(_mined(anchors, [tiny], logits, mine_protect=0.3)[0][0, 0])   # m1 protected it (holds all of it)


def test_small_plant_neighbour_stays_protected_with_mine_protect_px():
    anchors, targets, logits = _small_plant_case()
    hard, _ = _mined(anchors, targets, logits, inside_ignore=0.5, mine_protect=0.3, mine_protect_px=64)
    assert not bool(hard[0, 1]) and not bool(hard[0, 0])


def test_part_negatives_stay_minable_with_the_flag():
    anchors = torch.tensor([[100.0, 100.0, 160.0, 160.0], [20.0, 20.0, 430.0, 430.0], [0.0, 0.0, 30.0, 30.0]])
    targets = [{"boxes": torch.tensor([[20.0, 20.0, 430.0, 430.0]]), "labels": torch.tensor([1]),
                "whole": torch.tensor([True])}]
    logits = torch.zeros(1, 3, C)
    logits[0, :, 0] = 2.0
    logits[0, 0, 0] = -3.0                                 # a leaf-sized anchor inside the whole plant
    kw = dict(inside_ignore=0.5, part_negatives=0.3, neg_floor=1)
    assert bool(_mined(anchors, targets, logits, **kw)[0][0, 0])
    assert bool(_mined(anchors, targets, logits, **kw, mine_protect=0.3)[0][0, 0])


def test_negative_floor_only_on_images_without_positives():
    anchors, targets, logits = _small_plant_case()
    empty = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
    tg = [targets[0], empty]
    lg = logits.repeat(2, 1, 1)
    _, n_neg = _mined(anchors, tg, lg, neg_floor=32)
    assert n_neg[:, 0].tolist() == [32, 32]
    _, n_neg = _mined(anchors, tg, lg, neg_floor=32, neg_floor_empty=True)
    assert n_neg[:, 0].tolist() == [3, 32]


def test_composites_without_negatives():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        paths = _photos(root)
        items = _items(paths)
        kw = dict(root=root, items=items, size=S, low_light_p=0.0, photo="jitter", wb_p=0.0, p_comp=1.0, p_neg=0.0,
                  negs=[], vegs=paths, fallback_off=set(), comp_items=items)
        on, off = LiveBoxSet(**kw), LiveBoxSet(**kw, comp_negatives=False)
        for s in range(4):
            torch.manual_seed(s)
            a = on[0]
            torch.manual_seed(s)
            b = off[0]
            assert all(torch.equal(x, y) for x, y in zip(a[:3], b[:3]))
            assert a[4][1] is True and b[4][1] is False and len(b[4][0]) == 0


# ------------------------------------------------------------------------------------------ D-053 ATSS assignment
def _model_anchors(size=448):
    from transferner.train.train_detector import anchor_levels, anchors_for, build
    m = build(10, "mobilenetv4_conv_medium", size, pretrained=False, head="shared", min_ratio=0.1)
    return m, anchors_for(m, size, "cpu"), anchor_levels(m, size, "cpu")


def test_anchor_levels_follow_the_generator():
    m, anchors, lv = _model_anchors()
    assert len(lv) == len(anchors) == 6300 and lv.tolist() == sorted(lv.tolist())
    assert torch.bincount(lv).tolist() == [28 * 28 * 6, 14 * 14 * 6, 7 * 7 * 6, 4 * 4 * 6, 2 * 2 * 6, 6]
    wh = anchors[:, 2:] - anchors[:, :2]
    for l in range(6):                                             # one level: the same 6 shapes everywhere (unclamped)
        w = wh[lv == l]
        assert len({tuple(x) for x in w[:6].round(decimals=2).tolist()}) <= 6


def test_atss_gives_small_plants_more_positives_and_keeps_large_ones():
    from transferner.train.train_detector import atss_positives
    m, anchors, lv = _model_anchors()
    gt = torch.tensor([[[204.0, 204.0, 228.0, 228.0], [60.0, 60.0, 360.0, 380.0]]])   # a 24 px plant, a 300 px one
    valid = torch.tensor([[True, True]])
    iou = box_iou(gt.view(-1, 4), anchors).view(1, 2, -1)
    pos = atss_positives(gt, valid, anchors, iou, lv)
    n_small, n_large = int(pos[0, 0].sum()), int(pos[0, 1].sum())
    assert int((iou[0, 0] >= 0.5).sum()) == 0 and n_small >= 2          # IoU 0.5 gives it none (only the forced one)
    assert n_large >= 1 and abs(n_large - int((iou[0, 1] >= 0.5).sum())) <= 12
    c = (anchors[:, :2] + anchors[:, 2:]) / 2                           # positives' centres lie inside their GT
    for g in range(2):
        cc = c[pos[0, g]]
        assert ((cc[:, 0] > gt[0, g, 0]) & (cc[:, 0] < gt[0, g, 2]) & (cc[:, 1] > gt[0, g, 1]) & (cc[:, 1] < gt[0, g, 3])).all()


def test_atss_loss_runs_and_every_gt_keeps_a_positive():
    m, anchors, lv = _model_anchors()
    targets = [{"boxes": torch.tensor([[200.0, 200.0, 212.0, 212.0], [10.0, 10.0, 400.0, 420.0]]), "labels": torch.tensor([1, 2])},
               {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
    A = len(anchors)
    reg, logits = torch.randn(2, A, 4, requires_grad=True), torch.randn(2, A, C, requires_grad=True)
    st = {}
    lb, lc = ssd_loss_batched(MODEL, {"bbox_regression": reg, "cls_logits": logits}, anchors, targets, assign="atss",
                              levels=lv, neg_floor=32, inside_ignore=0.5, mine_protect=0.3, neg_floor_empty=True, stats=st)
    (lb + lc).backward()
    assert torch.isfinite(lb) and torch.isfinite(lc) and int(st["n_neg"][1, 0]) == 32
    iou = box_iou(targets[0]["boxes"], anchors)
    assert bool(st["blocked"][0, iou[0].argmax()]) and bool(st["blocked"][0, iou[1].argmax()])   # both GTs matched


def test_atss_small_keeps_iou_positives_and_adds_atss_only_for_small_plants():
    m, anchors, lv = _model_anchors()
    boxes = [[204.0, 204.0, 228.0, 228.0], [60.0, 60.0, 360.0, 380.0]]           # a 24 px plant, a 300 px one
    targets = [{"boxes": torch.tensor([b]), "labels": torch.tensor([1])} for b in boxes]
    A = len(anchors)
    reg, logits = torch.zeros(2, A, 4), torch.zeros(2, A, C)
    fg = {}
    for mode in ("iou", "atss", "atss_small"):
        st = {}                                       # no ignore rules: "blocked" is exactly the positive set
        ssd_loss_batched(MODEL, {"bbox_regression": reg, "cls_logits": logits}, anchors, targets, assign=mode, levels=lv,
                         stats=st)
        fg[mode] = st["blocked"]
    assert int(fg["iou"][0].sum()) == 1 and int(fg["atss_small"][0].sum()) == int(fg["atss"][0].sum()) >= 2
    assert bool((fg["atss_small"][1] == fg["iou"][1]).all())                    # the 300 px plant: today's positives
    assert int(fg["atss"][1].sum()) < int(fg["iou"][1].sum())                    # (plain ATSS gives it fewer)
    assert bool((fg["atss_small"] | ~fg["iou"]).all())                           # every IoU >= 0.5 positive is kept


def test_atss_oi_adds_atss_positives_only_to_class_agnostic_small_plants():
    m, anchors, lv = _model_anchors()
    b = [204.0, 204.0, 228.0, 228.0]                                              # a 24 px plant in both images
    targets = [{"boxes": torch.tensor([b]), "labels": torch.tensor([1])},          # an OWLv2 box (genus label)
               {"boxes": torch.tensor([b]), "labels": torch.tensor([-1])}]         # an Open Images box (class-agnostic)
    A = len(anchors)
    reg, logits = torch.zeros(2, A, 4), torch.zeros(2, A, C)
    fg = {}
    for mode in ("iou", "atss_small", "atss_oi"):
        st = {}
        ssd_loss_batched(MODEL, {"bbox_regression": reg, "cls_logits": logits}, anchors, targets, assign=mode, levels=lv,
                         stats=st)
        fg[mode] = st["blocked"]
    assert bool((fg["atss_oi"][0] == fg["iou"][0]).all()) and int(fg["iou"][0].sum()) == 1   # genus box: today's
    assert bool((fg["atss_oi"][1] == fg["atss_small"][1]).all()) and int(fg["atss_oi"][1].sum()) >= 2
