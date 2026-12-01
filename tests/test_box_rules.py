"""The app's live box rules (eval/box_rules.py, D-051) on synthetic inputs (CPU, no data):
organize's defaults equal app 0.7.2's rule, the spec's symmetric containment and its frame-fill guard, the
Kotlin parity fixture, the shown-box pipeline (gate, candidates, brackets), the whole-plant yardstick Y2 and
the paired bootstrap."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transferner.eval import box_rules as R
from transferner.eval.box_bootstrap import iter_photo_weights, match50, match50_targets, photo_weights

FIXTURE = Path(__file__).parent / "fixtures/box_rules_parity.json"
S = 448
FULL = [0.0, 0.0, 448.0, 448.0]


def _org(cands, thr=0.25, max_kept=4, guard=True, **t):
    a = np.array(cands, np.float64)
    return R.organize(a[:, :4], a[:, 4], thr, R.BoxTuning(**t), S, max_kept, guard)


def _random_cases(n, seed):
    rng = np.random.default_rng(seed)
    return [R._random_cands(rng, S) for _ in range(n)] + [R._targeted_cands(rng, S) for _ in range(n // 3)]


def test_defaults_are_app_072():
    t = R.BoxTuning()
    assert (t.secondary_offset, t.secondary_floor, t.containment, t.contain_exempt_fill, t.contain_outer_ratio,
            t.max_candidates, t.max_shown) == (0.15, 0.4, 0.8, 0.8, 0.0, 6, 3)
    for k, c in enumerate(_random_cases(600, 0)):
        a = np.array(c)
        for thr, tt in ((0.25, R.BoxTuning()), (0.0, R.BoxTuning(secondary_offset=0, secondary_floor=0)),
                        (0.4, R.BoxTuning(containment=0.5, secondary_floor=0.5)), (0.1, R.BoxTuning(containment=0.9))):
            mk = 1 + k % 5
            assert R.organize(a[:, :4], a[:, 4], thr, tt, S, mk) == R.organize_072(a[:, :4], a[:, 4], thr, tt, S, mk)


def test_from_json_reads_tuning_keys():
    t = R.BoxTuning.from_json({"presence_boxes": 0.5233, "secondary_floor": 0.5, "contain_outer_ratio": 0.8,
                               "max_candidates": 8, "label_tau_s": 0.56})
    assert t.presence_boxes == 0.5233 and t.secondary_floor == 0.5 and t.contain_outer_ratio == 0.8
    assert t.max_candidates == 8 and isinstance(t.max_candidates, int) and t.contain_exempt_fill == 0.8


def test_spec_cases():
    part, plant = [100, 100, 200, 200], [50, 50, 300, 300]
    # frame-fill exemption: a part inside a frame-filling box is kept today (B0), dropped when the exemption is off
    assert _org([FULL + [0.9], part + [0.8]]) == [0, 1]
    assert _org([FULL + [0.9], part + [0.8]], contain_exempt_fill=1.01) == [0]
    # containment only removes later boxes: a part scoring above its plant stays with B0
    assert _org([part + [0.9], plant + [0.8]]) == [0, 1]
    # C3: the plant replaces the part when it scores >= ratio x the part's score
    assert _org([part + [0.9], plant + [0.8]], contain_outer_ratio=0.8) == [1]
    assert _org([part + [0.9], plant + [0.7]], contain_outer_ratio=0.8) == [0, 1]
    # guard: a frame-filling box never replaces an earlier box, also with the exemption off (C4a) ...
    assert _org([part + [0.9], FULL + [0.85]], contain_outer_ratio=0.8) == [0, 1]
    assert _org([part + [0.9], FULL + [0.85]], contain_exempt_fill=1.01, contain_outer_ratio=0.8) == [0, 1]
    # ... but does without it (the plan's C4, replica only)
    assert _org([part + [0.9], FULL + [0.85]], guard=False, contain_exempt_fill=1.01, contain_outer_ratio=0.8) == [1]
    # replacement removes every contained kept box that passes the ratio, in kept order
    two = [part + [0.9], [10, 10, 60, 60, 0.85], [0, 0, 400, 400, 0.7]]
    assert _org(two, contain_outer_ratio=0.8) == [0, 2]                    # 0.7 >= 0.8 x 0.85 only
    assert _org(two, contain_outer_ratio=0.5) == [2]
    # containment is checked before replacement; ties at the threshold count (>=)
    assert _org([[0, 0, 10, 10, 0.9], [0, 0, 10, 12.5, 0.8]]) == [0]       # 0.8 inside
    assert _org([[0, 0, 10, 10, 0.9], [0, 0, 12.5, 12.5, 0.8]], contain_outer_ratio=0.8) == [1]
    # thresholds: the first kept box needs the slider, later ones max(slider + offset, floor), at most max
    assert _org([[0, 0, 10, 10, 0.45], [20, 20, 30, 30, 0.39]]) == [0]
    assert _org([[0, 0, 10, 10, 0.45], [20, 20, 30, 30, 0.4]]) == [0, 1]
    assert _org([[0, 0, 10, 10, 0.45], [20, 20, 30, 30, 0.45]], secondary_floor=0.5) == [0]
    assert _org([[i * 50.0, 0, i * 50.0 + 40, 40, 0.9 - 0.05 * i] for i in range(7)]) == [0, 1, 2, 3]
    assert _org([[i * 50.0, 0, i * 50.0 + 40, 40, 0.9 - 0.05 * i] for i in range(7)], max_kept=2) == [0, 1]
    # zero-area boxes are inside nothing
    assert _org([[5, 5, 5, 50, 0.9], [0, 0, 100, 100, 0.8]], contain_outer_ratio=0.8) == [0, 1]
    # fillsFrame stays at 0.8 of the frame in float32 (the bracket and the guard)
    assert R.fills_frame(np.array([0, 0, 448, 358.4])) and not R.fills_frame(np.array([0, 0, 448, 358.3]))


def test_app_boxes_matches_organize_without_thresholds():
    from transferner.train.train_detector import app_boxes
    n = 0
    for c in _random_cases(500, 1):
        a = np.array(c, np.float32)
        if len(np.unique(a[:, 4])) < len(a):                               # app_boxes' argsort is not stable on ties
            continue
        for ef, orr in ((0.8, 0.0), (0.8, 0.8), (1.01, 0.8), (1.01, 0.0)):
            k = R.organize(a[:, :4], a[:, 4], 0.0, R.BoxTuning(secondary_offset=0, secondary_floor=0,
                                                              contain_exempt_fill=ef, contain_outer_ratio=orr), S, 4)
            b, s = app_boxes(a[:, :4], a[:, 4], S, 0.8, 4, ef, orr)
            assert np.array_equal(a[k, :4], b) and np.array_equal(a[k, 4], s)
            n += 1
        b0, _ = app_boxes(a[:, :4], a[:, 4], S)                            # defaults = app 0.7.2
        assert np.array_equal(b0, a[R.organize_072(a[:, :4], a[:, 4], 0.0, R.BoxTuning(secondary_offset=0, secondary_floor=0), S), :4])
    assert n > 1500


def test_parity_fixture_matches_and_covers_the_rules():
    if not FIXTURE.exists():
        pytest.skip("fixture not written (python -m transferner.eval.box_rules parity)")
    doc = json.loads(FIXTURE.read_text())
    assert doc["size"] == S and len(doc["cases"]) >= 300
    cover = dict(symmetric=0, guard=0, exempt=0, max=0, frame=0)
    for c in doc["cases"]:
        a = np.array(c["cands"], np.float64)
        assert np.all(np.diff(a[:, 4]) <= 0)                                 # best first
        t = R.BoxTuning(**c["tuning"])
        k = R.organize(a[:, :4], a[:, 4], c["primary_thr"], t, doc["size"], c["max"])
        assert k == c["expect"], c
        if t.contain_outer_ratio > 0 and k != R.organize(a[:, :4], a[:, 4], c["primary_thr"], replace(t, contain_outer_ratio=0.0), S, c["max"]):
            cover["symmetric"] += 1
        if t.contain_outer_ratio > 0 and k != R.organize(a[:, :4], a[:, 4], c["primary_thr"], t, S, c["max"], guard=False):
            cover["guard"] += 1
        if k != R.organize(a[:, :4], a[:, 4], c["primary_thr"], replace(t, contain_exempt_fill=2.0), S, c["max"]):
            cover["exempt"] += 1
        cover["max"] += len(k) == c["max"]
        cover["frame"] += bool((R.area32(a[:, :4]) >= np.float32(0.8) * S * S).any())
    assert min(cover.values()) >= 25, cover
    # the fixture is what the current implementation writes (regenerate it after a rule change)
    assert R.parity_cases() == doc["cases"]


def test_shown_boxes_gate_candidates_and_bracket():
    t = R.BoxTuning(presence_boxes=0.5)
    cands = np.array([FULL + [0.9]] + [[i * 60.0, 300, i * 60.0 + 50, 350, 0.8 - 0.01 * i] for i in range(7)], np.float32)
    k, br = R.shown_boxes(cands[:, :4], cands[:, 4], 0.4, 0.25, t)
    assert k == [] and not br                                               # gated
    k, br = R.shown_boxes(cands[:, :4], cands[:, 4], 0.6, 0.25, t)
    assert k == [0, 1, 2] and br                                            # 4 kept of 6 candidates, 3 shown; bracket
    k, br = R.shown_boxes(cands[:, :4], cands[:, 4], 0.6, 0.25, replace(t, contain_exempt_fill=1.01))
    assert k == [0] and br                                                  # parts inside the frame-filling box go
    k, _ = R.shown_boxes(cands[:, :4], cands[:, 4], None, 0.25, replace(t, max_candidates=2, max_shown=5))
    assert k == [0, 1]
    k, br = R.shown_boxes(cands[1:, :4], cands[1:, 4], None, 0.25, t)
    assert not br


def test_app_slider_default_is_read_from_prefs():
    if not R.PREFS_KT.exists():
        pytest.skip("no app source")
    assert R.app_slider_default() == 0.25


def _toy_set(with_prompts=True):
    """3 photos. 0: a frame-filling plant box (target) with a leaf box inside it (a part target); 1: a small plant
    (target, 'a wildflower') beside a false box; 2: a box half inside a reject."""
    det = dict(img=np.array([0, 0, 1, 1, 2]), score=np.array([0.9, 0.85, 0.7, 0.6, 0.8], np.float32),
               box=np.array([FULL, [100, 100, 160, 160], [10, 10, 50, 50], [300, 300, 400, 400], [200, 200, 300, 300]], np.float32))
    gt_img = np.array([0, 0, 1, 2])
    gt_box = np.array([FULL, [100, 100, 160, 160], [10, 10, 50, 52], [0, 0, 40, 40]], np.float32)
    prompts = np.array(["a plant", "a leaf", "a wildflower", "a shrub"]) if with_prompts else None
    return R.EvalSet("toy", 3, det, gt_img, gt_box, prompts, np.array([2]), np.array([[180, 180, 320, 320]], np.float32))


def test_y2_split_and_ignore_rules():
    p = np.array(["a plant", "a leaf", "a wildflower", "a tree trunk", "moss"])
    w, part = R.y2_targets(p, "whole")
    assert w.tolist() == [True, False, True, False, True] and part.tolist() == [False, True, False, True, False]
    w, part = R.y2_targets(p, "ambiguous")
    assert w.tolist() == [True, False, False, False, True] and part.tolist() == [False, True, True, True, False]
    es = _toy_set()
    out = R.apply_rule(es, R.Rule("B0"), R.BoxTuning(), "app", 0.25)
    assert out["img"].tolist() == [0, 0, 1, 1, 2] and out["bracket"].tolist() == [True, False, False, False, False]
    # oi_eval's rule: the box half inside the reject matches no target -> dropped
    ig = R.ignored(out, 3, es.gt_img, es.gt_box, es.ign_img, es.ign_box)
    assert ig.tolist() == [False, False, False, False, True]
    res = R.score_set(es, out, R.apply_rule(es, R.Rule("B0"), R.BoxTuning(), "ap"), np.ones((1, 3)))
    assert res["y1_hits"].sum() == 3 and res["y1_false_rect"].sum() == 1 and res["y1_false_bracket"].sum() == 0
    # Y2: the leaf box is ignored (it matches a part target), the wildflower counts as a whole plant (< 10%)
    assert res["y2_hits"].sum() == 2 and res["y2_false_rect"].sum() == 1 and res["y2_hits_lt10"].sum() == 1
    assert res["y2_hits_ge80"].sum() == 1 and res["y2_targets"] == 3
    # Y2a: the wildflower box is ignored instead of hit
    assert res["y2a_hits"].sum() == 1 and res["y2a_false_rect"].sum() == 1 and res["y2a_targets"] == 2
    # C4a drops the leaf inside the frame-filling plant: a Y1 hit lost, nothing changes under Y2
    o4 = R.apply_rule(es, R.d051_rules()["C4a"], R.BoxTuning(), "app", 0.25)
    r4 = R.score_set(es, o4, R.apply_rule(es, R.d051_rules()["C4a"], R.BoxTuning(), "ap"), np.ones((1, 3)))
    assert r4["y1_hits"].sum() == 2 and r4["y2_hits"].sum() == 2
    # no prompts (Open Images): Y1 only
    r = R.score_set(_toy_set(False), out, out, np.ones((1, 3)))
    assert "y2_hits" not in r and r["y1_hits"].sum() == 3


def test_match50_targets_agrees_with_match50():
    rng = np.random.default_rng(3)
    gi = np.repeat(np.arange(40), rng.integers(1, 4, 40))
    xy = rng.uniform(0, 300, (len(gi), 2))
    gb = np.c_[xy, xy + rng.uniform(20, 120, (len(gi), 2))]
    di = np.r_[gi, gi, rng.integers(0, 40, 80)]
    db = np.r_[gb + rng.normal(0, 8, gb.shape), gb + rng.normal(0, 8, gb.shape), np.tile([10, 10, 60, 60], (80, 1))]
    d = dict(img=di, score=rng.uniform(0, 1, len(di)), box=db, gt_img=gi, gt_box=gb)
    tp, ioa = match50(d)
    tp2, ioa2, gt_of = match50_targets(d)
    assert np.array_equal(tp, tp2) and np.array_equal(ioa, ioa2)
    assert (gt_of[tp] >= 0).all() and (gt_of[~tp] == -1).all()
    assert len(np.unique(gt_of[tp])) == tp.sum() and np.array_equal(gi[gt_of[tp]], di[tp])


def test_bootstrap_is_reproducible_and_paired():
    w1 = photo_weights(50, 200, np.random.default_rng(0))
    w2 = photo_weights(50, 200, np.random.default_rng(0))
    assert np.array_equal(w1, w2) and (w1.sum(1) == 50).all()
    # the streamed resamples (box_bootstrap's CLI) are the matrix rows, and both are D-049's per-resample draws
    rng = np.random.default_rng(0)
    old = np.stack([rng.multinomial(50, np.full(50, 1 / 50)).astype(float) for _ in range(200)])
    assert np.array_equal(np.stack(list(iter_photo_weights(50, 200, np.random.default_rng(0)))), w1)
    assert np.array_equal(old, w1) and photo_weights(50, 0, np.random.default_rng(0)).shape == (0, 50)
    es = _toy_set()
    sets = {"toy": es}
    rules = {"B0": R.Rule("B0"), "C4a": R.d051_rules()["C4a"]}
    a = R.evaluate(sets, rules, R.BoxTuning(), 0.25, 300, log=lambda *_: None)
    b = R.evaluate(sets, rules, R.BoxTuning(), 0.25, 300, log=lambda *_: None)
    pd.testing.assert_frame_equal(a, b)
    base = a[a.rule == "B0"].iloc[0]
    assert base.d_y2_ap == 0 and base.d_y2_ap_lo == 0 and base.d_y2_ap_hi == 0 and base.d_y1_hits == 0
    c4a = a[a.rule == "C4a"].iloc[0]
    assert c4a.d_y1_hits == -1 and c4a.d_y1_hits_lo <= -1 <= c4a.d_y1_hits_hi


def test_criteria_and_choice():
    def row(s, rule, role="candidate", **kw):
        base = dict(set=s, rule=rule, role=role, photos=100, y2_hits=1000, y2_hits_lt25=100, d_y2_hits=0, d_y2_hits_lt25=0,
                    d_y2_ap_lo=0.0, d_y1_ap=0.5, y1_hits=500, d_y1_hits=0, d_y1_false_rect=0, d_y2_false_rect=0)
        return {**base, **kw}
    rows = []
    for s in ("r", "s", "o"):
        rows += [row(s, "B0"), row(s, "C3", d_y1_false_rect=-10), row(s, "C4a", d_y1_false_rect=-40),
                 row(s, "C1", d_y1_false_rect=-30), row(s, "A", role="reference", d_y1_false_rect=-90)]
    df = pd.DataFrame(rows)
    df.loc[df.set == "o", ["y2_hits", "y2_hits_lt25", "d_y2_hits", "d_y2_hits_lt25", "d_y2_ap_lo"]] = np.nan   # as evaluate()
    df.loc[(df.set == "s") & (df.rule == "C4a"), "d_y2_hits_lt25"] = -3                 # -3% of small plants: fails (a)
    c = R.criteria(df, "r", "s", "o")
    assert set(c.rule) == {"B0", "C3", "C4a", "C1"}                                       # references never compete
    assert not c.set_index("rule").loc["C4a"].passes and R.choose(c) == "C1"
    assert c.set_index("rule").loc["C4a"].fails == "s: whole plants < 25% -3 of 100 (limit -2%)"
    df.loc[df.rule != "B0", "d_y2_ap_lo"] = -0.006                                       # (c) fails for all but B0
    assert R.choose(R.criteria(df, "r", "s", "o")) == "B0"
    df.loc[:, "d_y2_ap_lo"] = 0.0
    df.loc[(df.set == "o") & (df.rule == "C1"), "d_y1_hits"] = -6                         # OI hits -1.2%: fails (b)
    assert R.choose(R.criteria(df, "r", "s", "o")) == "C3"


def test_decode_app_matches_the_training_box_coder():
    import math
    import torch
    from torchvision.models.detection._utils import BoxCoder
    rng = np.random.default_rng(4)
    xy = rng.uniform(0, 400, (500, 2))
    anchors = np.c_[xy, xy + rng.uniform(10, 200, (500, 2))].astype(np.float32)
    reg = rng.normal(0, 1.5, (500, 4)).astype(np.float32)
    reg[:5, 2:] = 30.0                                                     # clipped width/height
    side = {"anchors": anchors.tolist(), "size": S, "box_coder": {"weights": [10.0, 10.0, 5.0, 5.0], "clip": math.log(1000.0 / 16)}}
    ref = BoxCoder((10.0, 10.0, 5.0, 5.0)).decode_single(torch.from_numpy(reg), torch.from_numpy(anchors)).clamp(0, S).numpy()
    assert np.allclose(R.decode_app(reg, side), ref, atol=1e-2)


# same_photos: paired comparisons accept dumps rescaled from another input size (float rounding only)

def _set(gt_box, ign_box=None):
    ign_box = np.zeros((0, 4), np.float32) if ign_box is None else ign_box
    det = {"img": np.zeros(0, np.int64), "score": np.zeros(0, np.float32), "box": np.zeros((0, 4), np.float32)}
    return R.EvalSet("t", 1, det, np.zeros(len(gt_box), np.int64), gt_box, None,
                   np.zeros(len(ign_box), np.int64), ign_box)


def test_rounding_from_a_rescaled_dump_is_accepted_and_targets_are_shared():
    gt = np.array([[10.0, 20.0, 110.0, 220.0]], np.float32)
    a, b = _set(gt), _set(gt * np.float32(640 / 448) * np.float32(448 / 640))
    R.same_photos(a, b)
    assert b.gt_box is a.gt_box and np.array_equal(b.gt_area, a.gt_area)


def test_a_real_box_difference_still_fails():
    gt = np.array([[10.0, 20.0, 110.0, 220.0]], np.float32)
    with pytest.raises(AssertionError, match="gt_box differs"):
        R.same_photos(_set(gt), _set(gt + 1))


# D-053: Y2t treats 'a tree' trunk slices (over 3x taller than wide) as ambiguous; Y2 and Y2a are unchanged
def test_y2t_makes_trunk_slices_ambiguous():
    prompts = np.array(["a tree", "a tree", "a leaf", "a wildflower", "a plant"])
    boxes = np.array([[10, 0, 40, 200], [10, 0, 100, 200], [0, 0, 5, 50], [0, 0, 10, 10], [0, 0, 10, 100]], np.float32)
    w2, p2 = R.y2_targets(prompts, "whole")
    wa, pa = R.y2_targets(prompts, "ambiguous")
    wt, pt = R.y2_targets(prompts, "ambiguous_thin", boxes)
    assert w2.tolist() == [True, True, False, True, True] and wa.tolist() == [True, True, False, False, True]
    assert wt.tolist() == [False, True, False, False, True] and pt.tolist() == [True, False, True, True, False]
