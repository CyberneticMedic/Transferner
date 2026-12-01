"""Live detector data and export pieces on synthetic inputs (run: python tests/test_detector_live.py; CPU, no data):
the ignore boxes BoxSet carries through its crop (D-046b), the app graph's logit shift (D-048), its boxes output
(D-053: the training graph's regression, with the final cat in the quantizer-skipped BoxCat; the PT2E check runs in
the export venv only) and the box bootstrap's weighted AP50 (D-049)."""
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from transferner.eval.box_bootstrap import ap50, match50
from transferner.eval.metrics import coco_map
from transferner.export.detector_app import AppExport
from transferner.train.train_detector import BoxSet, build
from transferner.utils.config import load


def _photo(d: Path) -> str:
    r = np.random.default_rng(0)
    Image.fromarray(r.integers(0, 255, (300, 400, 3), dtype=np.uint8)).save(d / "a.jpg")
    return "a.jpg"


def test_boxset_ignore_boxes_follow_the_targets():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        p = _photo(root)
        frac = np.array([[0.1, 0.1, 0.6, 0.7]], np.float32)
        lab = np.array([5])
        ign = {p: np.array([[0.7, 0.2, 0.9, 0.4], [0.05, 0.8, 0.15, 0.95]], np.float32)}
        ev = BoxSet(root, [(p, frac, lab)], 448, False, ignore=ign)
        img, b, l, g, ig = ev.sample(0)
        assert img.shape == (3, 448, 448) and g == 5 and l.tolist() == [5]
        assert torch.allclose(b, torch.tensor(frac) * 448, atol=1e-3)
        assert torch.allclose(ig, torch.tensor(ign[p]) * 448, atol=1e-3)
        assert len(ev[0]) == 4 and torch.equal(ev[0][1], b)                  # the 4-tuple callers see no change
        tr = BoxSet(root, [(p, frac, lab)], 448, True, ignore=ign)
        for s in range(20):
            torch.manual_seed(s)
            img, b, l, g, ig = tr.sample(0)
            assert (l == 5).all() and len(b) == len(l) and ig.shape[1] == 4
            assert (ig >= 0).all() and (ig <= 448).all()
        no = BoxSet(root, [(p, frac, lab)], 448, False)
        assert no.sample(0)[4].shape == (0, 4)


def test_logit_shift_keeps_the_app_softmax():
    torch.manual_seed(0)
    G = 12
    m = build(G, load("detector")["model"]["backbone"], 224, pretrained=False, head="shared", image_aux=True,
              image_head=64).eval()
    x = torch.randn(3, 3, 224, 224)
    bias0 = m.head.image_cls[-1].bias.detach().clone()
    with torch.no_grad():
        ref = AppExport(m, regions=True).eval()(x)
        c = 40.0
        out = AppExport(m, regions=True, logit_shift=c).eval()(x)
    assert (out[0] >= 0).all() and (out[3] >= 0).all()
    assert torch.allclose(out[0], torch.relu(ref[0] + c), atol=1e-4)
    assert torch.allclose(out[3], torch.relu(ref[3] + c), atol=1e-4)
    assert torch.allclose(out[0].softmax(-1), ref[0].softmax(-1), atol=1e-6)
    assert torch.allclose(out[3].softmax(-1), ref[3].softmax(-1), atol=1e-6)
    assert torch.equal(out[1], ref[1]) and torch.equal(out[2], ref[2])     # objectness and boxes untouched
    assert torch.equal(m.head.image_cls[-1].bias, bias0)                     # the trained model is not changed


def test_app_boxes_equal_the_regression_head_and_share_one_range():
    from transferner.train.train_detector import Net
    torch.manual_seed(0)
    m = build(12, load("detector")["model"]["backbone"], 224, pretrained=False, head="shared", image_aux=True,
              image_head=64, min_ratio=0.1).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = Net(m)(x)["bbox_regression"]
        for regions in (False, True):
            assert torch.equal(AppExport(m, regions=regions).eval()(x)[2], ref)
    try:
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
        from transferner.export.detector_app import box_range_over_levels
        from transferner.export.litert import static_quantizer
    except ImportError:                                  # the training venv has no torchao: the export venv checks
        return
    exp = AppExport(m).eval()
    with torch.no_grad():                                # level 0 (first 6 x 14 x 14 x 4 values) gets a wide range
        for blk in exp.head.regression_head.module_list[0]:
            if isinstance(blk, torch.nn.Conv2d):
                blk.bias += torch.tensor([0.0, 0.0, -8.0, -8.0]).repeat(len(blk.bias) // 4)
    xs = torch.randn(8, 3, 224, 224)
    with torch.no_grad():
        ref = exp(xs)[2]
    lo = float(ref.min())
    for fix in (False, True):
        q = static_quantizer(False, "histogram")
        if fix:
            q = box_range_over_levels(q)
        g = prepare_pt2e(torch.export.export(exp, (xs[:1],)).module(), q)
        with torch.no_grad():
            for i in range(len(xs)):
                g(xs[i:i + 1])
        out = [n for n in g.graph.nodes if n.op == "output"][0].args[0][2]
        cat = out.args[0] if out.op == "call_module" else out
        assert cat.target == torch.ops.aten.cat.default
        obs = {id(getattr(g, n.target)): getattr(g, n.target) for n in [*cat.args[0], out] if n.op == "call_module"}
        assert len(obs) == (1 if fix else 0), len(obs)  # fixed: one observer on all six cat inputs and the output
        if fix:
            ob = next(iter(obs.values()))
            assert float(ob.min_val) <= lo + 1e-3        # it saw level 0's shrinkage


def test_anchor_level_index_follows_the_head_order():
    from transferner.export.detector_app import anchor_level_index
    from transferner.train.train_detector import anchor_levels
    m = build(12, load("detector")["model"]["backbone"], 448, pretrained=False, head="shared", image_aux=True,
              image_head=64, min_ratio=0.1).eval()
    lv = anchor_level_index(m, 448)
    assert len(lv) == 6300 and np.bincount(lv).tolist() == [4704, 1176, 294, 96, 24, 6]
    assert np.array_equal(lv, anchor_levels(m, 448, "cpu").numpy())        # the trainer's ATSS levels agree


def test_box_bootstrap_ap50_matches_coco_map():
    r = np.random.default_rng(1)
    n_img = 60
    gi = np.repeat(np.arange(n_img), r.integers(1, 4, n_img))
    xy = r.uniform(0, 300, (len(gi), 2))
    gb = np.c_[xy, xy + r.uniform(20, 120, (len(gi), 2))]
    di = np.r_[gi, r.integers(0, n_img, 150)]                                 # a jittered copy of each target + clutter
    jit = gb + r.normal(0, 15, gb.shape)
    xy2 = r.uniform(0, 300, (150, 2))
    db = np.r_[jit, np.c_[xy2, xy2 + r.uniform(10, 80, (150, 2))]]
    ds = r.uniform(0, 1, len(di))
    d = dict(img=di, score=ds, box=db, gt_img=gi, gt_box=gb)
    tp, ioa = match50(d)
    srt = np.argsort(-ds, kind="stable")
    ref = coco_map(di, np.zeros(len(di), int), ds, db, gi, np.zeros(len(gi), int), gb)["ap50"]
    assert abs(ap50(di[srt], tp[srt], gi, np.ones(n_img)) - ref) < 1e-9
    assert 0 < tp.sum() < len(gi) + 1 and ((ioa >= 0) & (ioa <= 1)).all()
    w = np.zeros(n_img); w[:30] = 1                                           # weights 0/1 = the AP of a photo subset
    keep = di < 30
    sub = coco_map(di[keep], np.zeros(keep.sum(), int), ds[keep], db[keep], gi[gi < 30], np.zeros((gi < 30).sum(), int), gb[gi < 30])
    assert abs(ap50(di[srt], tp[srt], gi, w) - sub["ap50"]) < 1e-9


if __name__ == "__main__":
    test_boxset_ignore_boxes_follow_the_targets()
    test_logit_shift_keeps_the_app_softmax()
    test_box_bootstrap_ap50_matches_coco_map()
    print("ok")
