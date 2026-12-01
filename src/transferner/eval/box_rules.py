"""The app's live box rules on still photos, and the D-051 rule selection (CPU only).

What the phone draws per frame (app 0.7.2, bundle 0.8), replicated from the Kotlin:
  1. ml/Models.kt: no box at all when the frame's top-5 whole-frame genus mass is below tuning.json
     presence_boxes (0.5233 in bundle 0.8). Here it is simulated on the float checkpoint's cached whole-frame
     logits (artifacts/detector/<name>/image_logits.npz); the threshold was fitted on the INT8 graph.
  2. core/Detections.boxes: top-300 anchors by objectness, greedy NMS (IoU > nms_iou, 0.55), first
     `max_candidates` (6) boxes. The --dump-dets detections are that list (top-300, NMS 0.55, first 100), so
     its first 6 boxes are the app's candidates.
  3. core/Live.kt BoxRules.organize (`organize` below, the D-051 spec): the first kept box needs the slider value
     (Prefs.kt default 0.25, read from the app source), later ones max(slider + secondary_offset,
     secondary_floor); a box `containment` inside a kept box is dropped unless that kept box covers
     >= contain_exempt_fill of the frame; with contain_outer_ratio > 0 a later box that does not fill the frame
     replaces the kept boxes it contains when it scores >= ratio x theirs; at most 4 kept.
  4. BoxTracker: shown after 2 consecutive matched frames, sorted by score, first `max_shown` (3). A still
     photo is treated as a steady stream of identical frames, which the tracker passes unchanged. Stills
     cannot model confirmation, coasting (a removed box still shows for 2 frames) or order flips between
     frames whose part and plant scores are close.
  5. ui/LiveScreen.kt:286: when the first shown box fills the frame (>= 80%), it is drawn as a "Plant fills the
     frame" bracket, not a rectangle. Brackets are counted apart from drawn rectangles.
All box arithmetic in `organize` is float32 in the Kotlin's order of operations, so the Kotlin port can be
checked against tests/fixtures/box_rules_parity.json exactly.

Yardsticks (all on detections dumped from the float checkpoint):
  Y1   the D-049 one: every boxes_v3 target; the box check's rejects (Open Images: its ignore boxes) as ignore
       regions with oi_eval's rule, applied AFTER the box rules (the app never sees them).
  Y2   whole plants: only whole-plant prompts are targets. An unmatched box that sits in, contains or matches a
       part target (a leaf, a flower, a fruit, a tree trunk), or sits in a reject, is neither hit nor false.
       'a wildflower' is a whole plant (Y2) or ambiguous, i.e. treated like a part (Y2a).
  AP50 under the app rules is the threshold-free app_boxes yardstick (all candidates, max 4, no slider, offset
  or floor); hits and false boxes are taken at the default slider with every threshold, the gate, 6 candidates
  and 3 shown. Paired photo bootstrap as eval/box_bootstrap.py (2,000 resamples, seed 0).

  python -m transferner.eval.box_rules select            # D-051 pre-registered selection on val, then test once,
                                                         # then the val_int8 rows: writes results/tables/box_rules_d051.csv
  python -m transferner.eval.box_rules parity            # writes tests/fixtures/box_rules_parity.json
  python -m transferner.eval.box_rules compare --a ops/dets_<A>_val.npz --b ops/dets_<B>_val.npz [--oi-a ..
      --oi-b ..] [--gate-a .. --gate-b ..]               # checkpoint B - A on val (dump_val.py, dump_oi.py), B0 rules
The val_int8 rows need ops/dets_d046_int8_valv1.npz, made once in the export venv by
  HIP_VISIBLE_DEVICES=-1 PYTHONPATH=src nice -n 19 .venv-export/bin/python -m transferner.eval.box_rules int8-dump --threads 4"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .box_bootstrap import ap50, match50_targets, photo_weights
from .metrics import box_iou_np

F = np.float32
SIZE = 448
FRAME_FILL = 0.8                                  # BoxRules.fillsFrame: the bracket, and the symmetric rule's guard
PART_PROMPTS = ("a leaf", "a flower", "a fruit", "a tree trunk")
AMBIGUOUS_PROMPTS = ("a wildflower",)             # mostly single flowers or flower heads by eye (D-051 review)
WHOLE_PROMPTS = ("a plant", "a tree", "a shrub", "grass", "a fern", "a vine", "moss", "a wildflower")
STRATA = (("lt10", 0.0, 0.10), ("10to25", 0.10, 0.25), ("25to80", 0.25, 0.80), ("ge80", 0.80, 9.0))
FINE_STRATA = (("lt02", 0.0, 0.02), ("02to10", 0.02, 0.10))   # D-053: distant plants (the < 10% stratum split)
THIN_TREE = 3.0                                    # D-053: an 'a tree' box over 3x taller than wide is a trunk slice
REPO = Path(__file__).resolve().parents[3]
PREFS_KT = REPO / "app/app/src/main/java/io/github/cyberneticmedic/transferner/data/Prefs.kt"


# ------------------------------------------------------------------------------------------ the app's rules
@dataclass(frozen=True)
class BoxTuning:
    """The tuning.json fields the live box path reads (core/Live.kt Tuning); defaults reproduce app 0.7.2."""
    presence_boxes: float = 0.0
    secondary_offset: float = 0.15
    secondary_floor: float = 0.4
    containment: float = 0.8
    contain_exempt_fill: float = 0.8              # > 1 turns the frame-fill exemption off
    contain_outer_ratio: float = 0.0              # 0 = off (the symmetric rule)
    max_candidates: int = 6
    max_shown: int = 3

    @classmethod
    def from_json(cls, d: dict) -> "BoxTuning":
        return cls(**{k: type(getattr(cls, k))(d[k]) for k in cls.__dataclass_fields__ if k in d})


def app_slider_default(prefs_kt: Path = PREFS_KT) -> float:
    """The box sensitivity slider's default (data/Prefs.kt: getFloat("box_threshold", 0.25f))."""
    m = re.search(r'getFloat\("box_threshold",\s*([0-9.]+)f\)', prefs_kt.read_text())
    if not m:
        raise ValueError(f"no box_threshold default in {prefs_kt}")
    return float(m.group(1))


def area32(b: np.ndarray) -> np.ndarray:
    """BoxRules.area in float32: max(0, x1 - x0) * max(0, y1 - y0)."""
    b = np.asarray(b, F).reshape(-1, 4)
    return np.maximum(F(0), b[:, 2] - b[:, 0]) * np.maximum(F(0), b[:, 3] - b[:, 1])


def inside32(b: np.ndarray) -> np.ndarray:
    """M[i, k] = BoxRules.inside(b_i, b_k): the share of b_i's area inside b_k (0 for an empty b_i), float32."""
    b = np.asarray(b, F).reshape(-1, 4)
    ix = np.maximum(F(0), np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]))
    iy = np.maximum(F(0), np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]))
    a = area32(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a[:, None] > 0, (ix * iy) / a[:, None], F(0)).astype(F)


def fills_frame(b, size: int = SIZE) -> bool:
    """BoxRules.fillsFrame: area >= 0.8 x size^2 (fixed; draws the bracket and guards the symmetric rule)."""
    return bool(area32(b)[0] >= F(FRAME_FILL) * F(size) * F(size))


def organize(box, score, primary_thr: float, t: BoxTuning, size: int = SIZE, max_kept: int = 4,
             guard: bool = True) -> list[int]:
    """BoxRules.organize (D-051 spec) on candidates best first -> indices of the kept boxes, in kept order.
    guard=False drops the symmetric rule's fillsFrame guard (the plan's C4; a reference, not in the app)."""
    b = np.asarray(box, F).reshape(-1, 4)
    s32 = np.asarray(score, F).reshape(-1)
    # float32 values compared as Python floats: exact, since every operand is a float32 computed as in Kotlin
    a = area32(b).tolist()
    M = inside32(b).tolist()
    s = s32.tolist()
    thr = F(primary_thr)
    secondary = float(max(thr + F(t.secondary_offset), F(t.secondary_floor)))
    thr = float(thr)
    exempt = float(F(t.contain_exempt_fill) * F(size) * F(size))
    frame = float(F(FRAME_FILL) * F(size) * F(size))
    contain = float(F(t.containment))
    outer32 = F(t.contain_outer_ratio)
    need = (outer32 * s32).tolist()                                     # ratio x k.score, float32
    outer = float(outer32)
    kept: list[int] = []
    for i in range(len(s)):
        if len(kept) >= max_kept:
            break
        if s[i] < (thr if not kept else secondary):
            continue
        if any(a[k] < exempt and M[i][k] >= contain for k in kept):
            continue
        if outer > 0 and (not guard or not a[i] >= frame):
            kept = [k for k in kept if not (M[k][i] >= contain and s[i] >= need[k])]
        kept.append(i)
    return kept


def organize_072(box, score, primary_thr: float, t: BoxTuning, size: int = SIZE, max_kept: int = 4) -> list[int]:
    """App 0.7.2's organize, verbatim (Live.kt before D-051): the reference the new defaults must reproduce."""
    b = np.asarray(box, F).reshape(-1, 4)
    a, M, s = area32(b).tolist(), inside32(b).tolist(), np.asarray(score, F).tolist()
    secondary = float(max(F(primary_thr) + F(t.secondary_offset), F(t.secondary_floor)))
    frame, contain = float(F(0.8) * F(size) * F(size)), float(F(t.containment))
    kept: list[int] = []
    for i in range(len(s)):
        if len(kept) >= max_kept:
            break
        if s[i] < (float(F(primary_thr)) if not kept else secondary):
            continue
        if any(not a[k] >= frame and M[i][k] >= contain for k in kept):
            continue
        kept.append(i)
    return kept


def nms(box: np.ndarray, iou_thr: float, max_keep: int) -> np.ndarray:
    """Greedy NMS of boxes already sorted best first (Detections.boxes: drop IoU > iou_thr), first max_keep."""
    if not len(box):
        return np.zeros(0, int)
    iou = box_iou_np(box.astype(np.float64), box.astype(np.float64))
    removed = np.zeros(len(box), bool)
    keep = []
    for i in range(len(box)):
        if removed[i]:
            continue
        keep.append(i)
        if len(keep) >= max_keep:
            break
        removed |= iou[i] > iou_thr
    return np.array(keep, int)


def shown_boxes(box, score, presence: float | None, slider: float, t: BoxTuning, size: int = SIZE,
                guard: bool = True) -> tuple[list[int], bool]:
    """One frame, as Models.kt + the tracker at steady state: candidates best first (after NMS) -> indices of the
    boxes shown, best first, and whether the first one is drawn as the 'Plant fills the frame' bracket."""
    if presence is not None and presence < t.presence_boxes:
        return [], False
    n = min(len(score), t.max_candidates)
    kept = organize(box[:n], score[:n], slider, t, size, 4, guard)
    s = np.asarray(score, F)
    kept = sorted(kept, key=lambda k: -float(s[k]))[:t.max_shown]      # tracker: sortedByDescending, stable
    return kept, bool(kept) and fills_frame(np.asarray(box)[kept[0]], size)


@dataclass(frozen=True)
class Rule:
    """A named box rule: tuning overrides on the bundle's tuning, plus replica-only references."""
    name: str
    over: dict = field(default_factory=dict)
    nms_iou: float | None = None                  # detector sidecar postprocess.nms_iou (option A)
    guard: bool = True
    role: str = "candidate"                       # candidate | reference

    def tuning(self, base: BoxTuning) -> BoxTuning:
        return replace(base, **self.over)


def d051_rules() -> dict[str, Rule]:
    """The pre-registered D-051 candidates (B0, C3, C4a, C1, each also with secondary_floor 0.5) and references."""
    base = {"B0": {}, "C3": dict(contain_outer_ratio=0.8), "C4a": dict(contain_exempt_fill=1.01, contain_outer_ratio=0.8),
            "C1": dict(contain_exempt_fill=1.01)}
    rules = {}
    for k, v in base.items():
        rules[k] = Rule(k, v)
        rules[f"{k}+floor0.5"] = Rule(f"{k}+floor0.5", {**v, "secondary_floor": 0.5})
    rules["A"] = Rule("A", dict(containment=0.5), nms_iou=0.4, role="reference")
    rules["C4"] = Rule("C4", dict(contain_exempt_fill=1.01, contain_outer_ratio=0.8), guard=False, role="reference")
    return rules


# ------------------------------------------------------------------------------------------ data
@dataclass
class EvalSet:
    """One evaluation set: detections (best first within a photo), targets, ignore regions, gate."""
    name: str
    n: int
    det: dict                                     # img, score, box: the --dump-dets list (NMS 0.55, top 100)
    gt_img: np.ndarray
    gt_box: np.ndarray
    gt_prompt: np.ndarray | None                  # None: every target is a whole plant (Open Images)
    ign_img: np.ndarray
    ign_box: np.ndarray
    gate: np.ndarray | None = None                # presence >= presence_boxes per photo (None: not simulated)
    pre: dict | None = None                       # pre-NMS top-300 (exact NMS sweeps), same photo index

    def __post_init__(self):
        self.det = _sorted(self.det)
        self.st = np.searchsorted(self.det["img"], np.arange(self.n + 1))
        if self.pre is not None:
            self.pre = _sorted(self.pre)
            self.pst = np.searchsorted(self.pre["img"], np.arange(self.n + 1))
        self.gt_area = (self.gt_box[:, 2] - self.gt_box[:, 0]) * (self.gt_box[:, 3] - self.gt_box[:, 1]) / SIZE / SIZE

    def cands(self, im: int, nms_iou: float | None, keep: int) -> tuple[np.ndarray, np.ndarray]:
        if nms_iou is None:
            s, e = self.st[im], self.st[im + 1]
            return self.det["box"][s:e], self.det["score"][s:e]
        src, st = (self.pre, self.pst) if self.pre is not None else (self.det, self.st)
        s, e = st[im], st[im + 1]
        k = nms(src["box"][s:e], nms_iou, keep)
        return src["box"][s:e][k], src["score"][s:e][k]


def _sorted(d: dict) -> dict:
    o = np.lexsort((-d["score"], d["img"]))
    return {k: np.asarray(d[k])[o] for k in ("img", "score", "box")}


def subset(es: EvalSet, keep: np.ndarray, name: str) -> EvalSet:
    """The photos where keep is True, renumbered 0..k-1."""
    new = np.cumsum(keep) - 1
    def sub(d):
        m = keep[d["img"]]
        return dict(img=new[d["img"][m]], score=d["score"][m], box=d["box"][m])
    gm, im_ = keep[es.gt_img], keep[es.ign_img]
    return EvalSet(name, int(keep.sum()), sub(es.det), new[es.gt_img[gm]], es.gt_box[gm],
                   None if es.gt_prompt is None else es.gt_prompt[gm], new[es.ign_img[im_]], es.ign_box[im_],
                   None if es.gate is None else es.gate[keep], None if es.pre is None else sub(es.pre))


def _labels(root: Path, rel: str) -> list:
    return json.loads((root / rel).read_text())["genera"]


def target_table(root: Path, split: str, model: str = "mnv4_live_d046", eval_genera: str = "mnv4_live_d044",
                 cache: Path | None = None) -> pd.DataFrame:
    """Every target of the real-photo dump of `split`, in the dump's order (train_detector.load_items with
    fallback 'keep' on boxes_v3 and the model's genera, --eval-genera, real = no fallback box): photo index k,
    path, uuid, prompt, box (fractions), scene index (-1 if not in the scene slice), and whether all the photo's
    non-fallback boxes come from the v1/rebox OWLv2 runs (the test-like labels)."""
    cache = cache or root / f"ops/box_rules_d051/targets_{split}_{model}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from ..data.pseudo_boxes import drop_nested
    raw = pd.read_parquet(root / "manifests/boxes_v3.parquet")
    img = pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path"])
    bx = raw[~raw.uuid.isin(set(pd.read_parquet(root / "manifests/exclude_uuids.parquet", columns=["uuid"]).uuid))]
    bx = drop_nested(bx).merge(img, on="uuid")
    bx = bx[bx.genus.isin(set(_labels(root, f"artifacts/detector/{model}/labels.json")))]
    d = bx[bx.split == split].sort_values("uuid", kind="stable")
    first = d.groupby("uuid", sort=False).genus.first()
    ok = set(first[first.isin(set(_labels(root, f"artifacts/detector/{eval_genera}/labels.json")))].index)
    fb = set(raw[raw.fallback].merge(img, on="uuid").path)
    d = d[d.uuid.isin(ok) & ~d.path.isin(fb)].copy()
    d["k"] = d.groupby("uuid", sort=False).ngroup()
    sp = root / f"ops/mining-20261124/mine/out/eval_slice_{split}.parquet"
    sc_paths = set(pd.read_parquet(sp, columns=["path"]).path)
    ph = d.drop_duplicates("k")[["k", "path"]]
    is_sc = ph.path.isin(sc_paths).to_numpy()
    d["scene_k"] = d.k.map(dict(zip(ph.k, np.where(is_sc, np.cumsum(is_sc) - 1, -1))))
    src = raw[~raw.fallback].groupby("uuid").src.agg(lambda s: set(s) <= {"v1", "rebox"})
    d["v1rebox"] = d.uuid.map(src).fillna(False).astype(bool)
    out = d[["k", "scene_k", "path", "uuid", "genus", "prompt", "src", "v1rebox", "x0", "y0", "x1", "y1"]].reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def presence(root: Path, split: str, model: str = "mnv4_live_d046") -> pd.Series:
    """Top-5 whole-frame genus mass per photo path, from the float checkpoint's cached logits."""
    z = np.load(root / f"artifacts/detector/{model}/image_logits.npz")
    lg = z[f"{split}_logits"]
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return pd.Series(np.sort(p, 1)[:, -5:].sum(1), index=z[f"{split}_path"])


def _npz(path: Path) -> dict:
    z = np.load(path)
    out = {}
    for f in z.files:
        key, fld = f.split("__")
        out.setdefault(key, {})[fld] = z[f]
    return out


def photo_sets(root: Path, split: str, dets: str, pre: str | None, t: BoxTuning, model: str = "mnv4_live_d046",
               v1rebox_only: bool = False) -> dict[str, EvalSet]:
    """The real-photo and scene sets of a --dump-dets npz (and its _pre.npz), with prompts, rejects and gate."""
    tt = target_table(root, split, model)
    D = _npz(root / dets)
    P = _npz(root / pre) if pre else {}
    pres = presence(root, split, model)
    ib = pd.read_parquet(root / "manifests/boxes_v3_ignore.parquet", columns=["uuid", "x0", "y0", "x1", "y1"])
    out = {}
    for tag, key, kcol in (("real", "real_boxes", "k"), ("scene", "scene", "scene_k")):
        t_ = tt[tt[kcol] >= 0]
        raw = D[f"{key}_no_ignore_raw"]
        exp = (t_[["x0", "y0", "x1", "y1"]].to_numpy(F) * F(SIZE))
        assert np.array_equal(t_[kcol].to_numpy(), raw["gt_img"]), f"{tag}: target order differs from the dump"
        assert np.abs(exp - raw["gt_box"]).max() < 0.01, f"{tag}: target boxes differ from the dump"
        ph = t_.drop_duplicates(kcol).sort_values(kcol)
        n = len(ph)
        k_of = dict(zip(ph.uuid, ph[kcol]))
        ig = ib[ib.uuid.isin(k_of)]
        pr = pres.reindex(ph.path).to_numpy()
        assert not np.isnan(pr).any(), f"{tag}: photos without cached logits"
        es = EvalSet(f"{split}_{tag}", n, raw, raw["gt_img"], raw["gt_box"], t_.prompt.to_numpy(),
                     ig.uuid.map(k_of).to_numpy(int), ig[["x0", "y0", "x1", "y1"]].to_numpy(F) * F(SIZE),
                     pr >= t.presence_boxes, P.get(key))
        if v1rebox_only and tag == "real":
            es = subset(es, ph.v1rebox.to_numpy(), f"{split}_real_v1rebox")
        out[tag] = es
    return out


def oi_set(root: Path, split: str, dets: str = "ops/dets_d046_oi.npz") -> EvalSet:
    """Open Images val/test halves (human boxes; ignore boxes for groups and flowers). No cached whole-frame
    logits exist for these photos, so the presence gate is not simulated (it is the same for every rule)."""
    D = _npz(root / dets)[f"oi_{split}_no_ignore_raw"]
    ig = _npz(root / dets.replace(".npz", "_ignore.npz"))[split]
    n = int(max(D["img"].max(), D["gt_img"].max(), ig["img"].max()) + 1)
    return EvalSet(f"oi_{split}", n, D, D["gt_img"], D["gt_box"], None, ig["img"].astype(int), ig["box"].astype(F))


# ------------------------------------------------------------------------------------------ applying rules
def apply_rule(es: EvalSet, rule: Rule, base: BoxTuning, mode: str, slider: float = 0.25) -> dict:
    """mode 'app': what the phone shows at `slider` (gate, max_candidates, organize, max_shown), with a bracket
    flag per box. mode 'ap': the threshold-free yardstick (all candidates, structural rules only, max 4)."""
    t = rule.tuning(base)
    if mode == "ap":
        t = replace(t, secondary_offset=0.0, secondary_floor=0.0)
    I, S, B, BR = [], [], [], []
    for im in range(es.n):
        if mode == "app" and es.gate is not None and not es.gate[im]:
            continue
        b, s = es.cands(im, rule.nms_iou, t.max_candidates if mode == "app" else 100)
        if not len(s):
            continue
        if mode == "app":
            k, br = shown_boxes(b, s, None, slider, t, SIZE, rule.guard)
            flags = [br] + [False] * (len(k) - 1) if k else []
        else:
            k = organize(b, s, 0.0, t, SIZE, 4, rule.guard)
            flags = [False] * len(k)
        I += [im] * len(k)
        S.append(s[k])
        B.append(b[k])
        BR += flags
    cat = lambda x, sh: np.concatenate(x) if x else np.zeros(sh, F)
    return dict(img=np.array(I, int), score=cat(S, (0,)).astype(F), box=cat(B, (0, 4)).astype(F).reshape(-1, 4),
                bracket=np.array(BR, bool))


def _ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len a, len b) share of each a inside each b."""
    ix = np.clip(np.minimum(a[:, None, 2], b[:, 2]) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[:, 3]) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    return ix * iy / np.clip((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-6, None)[:, None]


def _groups(img: np.ndarray, n: int) -> list[np.ndarray]:
    o = np.argsort(img, kind="stable")
    st = np.searchsorted(img[o], np.arange(n + 1))
    return [o[st[i]:st[i + 1]] for i in range(n)]


def ignored(d: dict, n: int, gt_img, gt_box, ign_img, ign_box) -> np.ndarray:
    """oi_eval's rule: a detection at least half inside an ignore region whose IoU with every target is < 0.5."""
    out = np.zeros(len(d["img"]), bool)
    gg, ig, dg = _groups(gt_img, n), _groups(ign_img, n), _groups(d["img"], n)
    for im in range(n):
        g, j = ig[im], dg[im]
        if not len(g) or not len(j):
            continue
        b = d["box"][j].astype(np.float64)
        inside = _ioa(b, ign_box[g].astype(np.float64)).max(1) >= 0.5
        t = gg[im]
        hit = box_iou_np(b, gt_box[t].astype(np.float64)).max(1) >= 0.5 if len(t) else np.zeros(len(j), bool)
        out[j] = inside & ~hit
    return out


def y2_targets(prompts: np.ndarray, wildflower: str = "whole", boxes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """-> (whole-plant target mask, part/ambiguous target mask) for Y2 ('whole'), Y2a ('ambiguous') or Y2t
    ('ambiguous_thin': Y2a, and 'a tree' boxes over THIN_TREE x taller than wide, trunk slices by eye (D-053), are
    ambiguous too; needs the boxes)."""
    p = np.asarray(prompts).astype(str)
    part = np.isin(p, PART_PROMPTS)
    amb = np.isin(p, AMBIGUOUS_PROMPTS)
    if wildflower == "whole":
        return ~part, part
    if wildflower == "ambiguous":
        return ~part & ~amb, part | amb
    if wildflower == "ambiguous_thin":
        b = np.asarray(boxes, np.float64)
        amb = amb | ((p == "a tree") & ((b[:, 3] - b[:, 1]) > THIN_TREE * (b[:, 2] - b[:, 0])))
        return ~part & ~amb, part | amb
    raise ValueError(wildflower)


def y2_ignored(d: dict, n: int, tp: np.ndarray, part_img, part_box, ign_img, ign_box) -> np.ndarray:
    """Y2: an unmatched detection is ignored when it sits in (IoA >= 0.5), contains (the part >= 0.8 inside it) or
    matches (IoU >= 0.5) a part target, or sits in a reject (IoA >= 0.5)."""
    out = np.zeros(len(d["img"]), bool)
    pg, ig = _groups(part_img, n), _groups(ign_img, n)
    for j in np.flatnonzero(~tp):
        im = d["img"][j]
        b = d["box"][j:j + 1].astype(np.float64)
        g = pg[im]
        if len(g):
            pb = part_box[g].astype(np.float64)
            if _ioa(b, pb).max() >= .5 or _ioa(pb, b).max() >= .8 or box_iou_np(b, pb).max() >= .5:
                out[j] = True
                continue
        g = ig[im]
        if len(g) and _ioa(b, ign_box[g].astype(np.float64)).max() >= .5:
            out[j] = True
    return out


# ------------------------------------------------------------------------------------------ scoring
def score_set(es: EvalSet, out_app: dict, out_ap: dict, W: np.ndarray) -> dict:
    """Per-photo counts and AP50 (full sample and per bootstrap resample) of one rule on one set."""
    n = es.n
    r: dict = {}
    w1 = np.ones(n)

    def ap_with(d, keep, gi, gb):
        dd = dict(img=d["img"][keep], score=d["score"][keep], box=d["box"][keep], gt_img=gi, gt_box=gb)
        tp, _, _ = match50_targets(dd)
        o = np.argsort(-dd["score"], kind="stable")
        return ap50(dd["img"][o], tp[o], gi, w1), np.array([ap50(dd["img"][o], tp[o], gi, w) for w in W])

    def per_photo(img, m):
        return np.bincount(img[m], minlength=n).astype(float)

    # Y1 (or Open Images): rules, then the ignore drop, then match
    for mode, d in (("ap", out_ap), ("app", out_app)):
        keep = ~ignored(d, n, es.gt_img, es.gt_box, es.ign_img, es.ign_box)
        if mode == "ap":
            r["y1_ap"], r["y1_ap_b"] = ap_with(d, keep, es.gt_img, es.gt_box)
            continue
        dd = dict(img=d["img"][keep], score=d["score"][keep], box=d["box"][keep], gt_img=es.gt_img, gt_box=es.gt_box)
        tp, _, _ = match50_targets(dd)
        br = d["bracket"][keep]
        r["y1_hits"] = per_photo(dd["img"], tp)
        r["y1_false_rect"] = per_photo(dd["img"], ~tp & ~br)
        r["y1_false_bracket"] = per_photo(dd["img"], ~tp & br)
        r["shown"] = per_photo(d["img"], np.ones(len(d["img"]), bool))
        r["brackets"] = per_photo(d["img"], d["bracket"])
    if es.gt_prompt is None:                                            # Open Images: all targets whole plants
        r["y2_hits_strata"] = None
        return r
    for tag, wf in (("y2", "whole"), ("y2a", "ambiguous"), ("y2t", "ambiguous_thin")):
        whole, part = y2_targets(es.gt_prompt, wf, es.gt_box)
        gi, gb, pi_, pb = es.gt_img[whole], es.gt_box[whole], es.gt_img[part], es.gt_box[part]
        ga = es.gt_area[whole]
        for mode, d in (("ap", out_ap), ("app", out_app)):
            dd = dict(img=d["img"], score=d["score"], box=d["box"], gt_img=gi, gt_box=gb)
            tp, _, gt_of = match50_targets(dd)
            ig = y2_ignored(d, n, tp, pi_, pb, es.ign_img, es.ign_box)
            if mode == "ap":
                k = ~ig
                o = np.argsort(-d["score"][k], kind="stable")
                i2, t2 = d["img"][k][o], tp[k][o]
                r[f"{tag}_ap"] = ap50(i2, t2, gi, w1)
                r[f"{tag}_ap_b"] = np.array([ap50(i2, t2, gi, w) for w in W])
                continue
            r[f"{tag}_hits"] = per_photo(d["img"], tp)
            r[f"{tag}_false_rect"] = per_photo(d["img"], ~tp & ~ig & ~d["bracket"])
            r[f"{tag}_false_bracket"] = per_photo(d["img"], ~tp & ~ig & d["bracket"])
            hit_t = np.zeros(len(gi), bool)
            hit_t[gt_of[tp]] = True
            r[f"{tag}_targets"] = len(gi)
            for sname, lo, hi in STRATA + FINE_STRATA:
                m = (ga >= lo) & (ga < hi)
                r[f"{tag}_hits_{sname}"] = np.bincount(gi[hit_t & m], minlength=n).astype(float)
                r[f"{tag}_targets_{sname}"] = int(m.sum())
            r[f"{tag}_hits_lt25"] = r[f"{tag}_hits_lt10"] + r[f"{tag}_hits_10to25"]
            r[f"{tag}_targets_lt25"] = r[f"{tag}_targets_lt10"] + r[f"{tag}_targets_10to25"]
    return r


COUNTS = ["y1_hits", "y1_false_rect", "y1_false_bracket", "shown", "brackets"]
Y2_COUNTS = [f"{t}_{c}" for t in ("y2", "y2a", "y2t") for c in ("hits", "false_rect", "false_bracket", "hits_lt10", "hits_10to25",
                                                                  "hits_25to80", "hits_ge80", "hits_lt25", "hits_lt02", "hits_02to10")]


def summarise(es: EvalSet, res: dict, base: dict, W: np.ndarray) -> dict:
    """One CSV row: totals, changes against the baseline rule and their paired 95% intervals."""
    row = dict(set=es.name, photos=es.n, targets=len(es.gt_img))
    ci = lambda x: np.percentile(x, [2.5, 97.5])
    for k in ("y1_ap", "y2_ap", "y2a_ap", "y2t_ap"):
        if k not in res:
            continue
        row[k] = res[k]
        row[f"d_{k}"] = res[k] - base[k]
        row[f"d_{k}_lo"], row[f"d_{k}_hi"] = ci(res[f"{k}_b"] - base[f"{k}_b"])
    for k in COUNTS + (Y2_COUNTS if "y2_hits" in res else []):
        tot, d = res[k].sum(), res[k] - base[k]
        row[k] = int(tot)
        row[f"d_{k}"] = int(d.sum())
        row[f"d_{k}_lo"], row[f"d_{k}_hi"] = ci(W @ d)
    for k in ("y2_targets", "y2_targets_lt25", "y2a_targets", "y2t_targets"):
        if k in res:
            row[k] = res[k]
    row["false_rect_per_photo"] = row["y1_false_rect"] / es.n
    row["photos_with_false_rect"] = float((res["y1_false_rect"] > 0).mean())
    return row


def evaluate(sets: dict[str, EvalSet], rules: dict[str, Rule], base_t: BoxTuning, slider: float, n_boot: int,
             log=print) -> pd.DataFrame:
    rows = []
    for sname, es in sets.items():
        W = photo_weights(es.n, n_boot, np.random.default_rng(0))
        base = None
        for rname, rule in rules.items():
            t0 = time.time()
            res = score_set(es, apply_rule(es, rule, base_t, "app", slider), apply_rule(es, rule, base_t, "ap"), W)
            if base is None:
                assert rname == "B0", "the first rule is the baseline"
                base = res
            row = dict(rule=rname, role=rule.role, **summarise(es, res, base, W))
            rows.append(row)
            msg = (f"{es.name:18s} {rname:12s} Y1 AP {row['y1_ap']:.4f} ({row['d_y1_ap']:+.4f}) hits {row['y1_hits']} "
                   f"({row['d_y1_hits']:+d}) false rect {row['y1_false_rect']} ({row['false_rect_per_photo']:.3f}/photo, "
                   f"{row['d_y1_false_rect']:+d}) brackets false {row['y1_false_bracket']}")
            if "y2_ap" in row:
                msg += (f" | Y2 AP {row['y2_ap']:.4f} ({row['d_y2_ap']:+.4f} [{row['d_y2_ap_lo']:+.4f}, {row['d_y2_ap_hi']:+.4f}]) "
                        f"hits {row['y2_hits']}/{row['y2_targets']} ({row['d_y2_hits']:+d}) <25% {row['y2_hits_lt25']}/"
                        f"{row['y2_targets_lt25']} ({row['d_y2_hits_lt25']:+d}) false rect {row['y2_false_rect']}")
            log(msg + f"  [{time.time() - t0:.0f} s]")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ selection
def criteria(df: pd.DataFrame, real: str, scene: str, oi: str) -> pd.DataFrame:
    """The D-051 pre-registered pass rule (versus B0, all VAL; see DECISIONS.md D-051), one row per candidate.
    The scene set is a subset of the real-photo set (all 2,563 val scenes are in the v1/rebox slice; every test
    scene is a test real photo), so its criteria are a harder sub-population check, not an independent
    replication. The tie-break follows the pre-registered 'real photos + scenes combined' literally: removed
    rectangles and photos of both sets are summed, so a scene photo counts twice."""
    out = []
    g = {s: df[df.set == s].set_index("rule") for s in (real, scene, oi)}
    b = {s: g[s].loc["B0"] for s in g}
    for rule in g[real].index:
        if g[real].loc[rule, "role"] != "candidate":
            continue
        why = []
        for s in (real, scene):
            r = g[s].loc[rule]
            if r.d_y2_hits < -0.01 * b[s].y2_hits:
                why.append(f"{s}: whole-plant hits {int(r.d_y2_hits):+d} of {int(b[s].y2_hits)} (limit -1%)")
            if r.d_y2_hits_lt25 < -0.02 * b[s].y2_hits_lt25:
                why.append(f"{s}: whole plants < 25% {int(r.d_y2_hits_lt25):+d} of {int(b[s].y2_hits_lt25)} (limit -2%)")
            if r.d_y2_ap_lo < -0.005:
                why.append(f"{s}: Y2 AP50 change lower bound {r.d_y2_ap_lo:+.4f} (limit -0.005)")
        r = g[oi].loc[rule]
        if r.d_y1_ap < -0.005:
            why.append(f"{oi}: app-rule AP50 {r.d_y1_ap:+.4f} (limit -0.005)")
        if r.d_y1_hits < -0.01 * b[oi].y1_hits:
            why.append(f"{oi}: hits {int(r.d_y1_hits):+d} of {int(b[oi].y1_hits)} (limit -1%)")
        removed = -(g[real].loc[rule].d_y1_false_rect + g[scene].loc[rule].d_y1_false_rect)
        per = removed / (g[real].loc[rule].photos + g[scene].loc[rule].photos)
        removed2 = -(g[real].loc[rule].d_y2_false_rect + g[scene].loc[rule].d_y2_false_rect)
        out.append(dict(rule=rule, passes=not why, false_rect_removed_per_photo=per,
                        y2_false_rect_removed_per_photo=removed2 / (g[real].loc[rule].photos + g[scene].loc[rule].photos),
                        fails="; ".join(why)))
    return pd.DataFrame(out)


def choose(crit: pd.DataFrame) -> str:
    """The passing candidate that removes the most drawn false rectangles per photo; B0 if none passes."""
    ok = crit[crit.passes]
    if ok.empty:
        return "B0"
    return str(ok.sort_values("false_rect_removed_per_photo", ascending=False, kind="stable").rule.iloc[0])


def tuning_snippet(rule: Rule, base: BoxTuning) -> dict:
    t = rule.tuning(base)
    keys = ("secondary_offset", "secondary_floor", "containment", "contain_exempt_fill", "contain_outer_ratio",
            "max_candidates", "max_shown")
    return {k: getattr(t, k) for k in keys}


# ------------------------------------------------------------------------------------------ parity fixture
def parity_cases(n_random: int = 400, n_targeted: int = 120, seed: int = 51, size: int = SIZE) -> list[dict]:
    """Hand-made and random organize cases (candidates best first) with the expected kept indices."""
    rng = np.random.default_rng(seed)
    T = {"B0": BoxTuning(), "C3": BoxTuning(contain_outer_ratio=0.8),
         "C4a": BoxTuning(contain_exempt_fill=1.01, contain_outer_ratio=0.8), "C1": BoxTuning(contain_exempt_fill=1.01)}
    full = [0.0, 0.0, float(size), float(size)]
    hand = [
        # (cands, primary, tuning)
        ([full + [0.9], [100, 100, 200, 200, 0.8]], 0.25, "B0"),           # part inside a frame-filling box: kept today
        ([full + [0.9], [100, 100, 200, 200, 0.8]], 0.25, "C4a"),          # ... dropped with the exemption off
        ([[100, 100, 200, 200, 0.9], [50, 50, 300, 300, 0.8]], 0.25, "B0"),   # plant scoring below its part: both kept
        ([[100, 100, 200, 200, 0.9], [50, 50, 300, 300, 0.8]], 0.25, "C3"),   # symmetric: the plant replaces the part
        ([[100, 100, 200, 200, 0.9], [50, 50, 300, 300, 0.7]], 0.25, "C3"),   # 0.7 < 0.8 x 0.9: both kept
        ([[100, 100, 200, 200, 0.9], [50, 50, 300, 300, 0.72]], 0.25, "C3"),  # 0.72 vs 0.8f x 0.9f: float32 boundary
        ([[100, 100, 200, 200, 0.9], full + [0.85]], 0.25, "C3"),          # guard: a frame-filling box replaces nothing
        ([[100, 100, 200, 200, 0.9], full + [0.85]], 0.25, "C4a"),
        ([[100, 100, 200, 200, 0.9], [10, 10, 60, 60, 0.85], [0, 0, 400, 400, 0.7]], 0.25, "C3"),  # ratio: one of two
        ([[100, 100, 200, 200, 0.9], [210, 100, 300, 200, 0.88], [90, 90, 310, 210, 0.8]], 0.25, "C3"),  # removes two
        ([[0, 0, 10, 10, 0.9], [0, 0, 10, 12.5, 0.8]], 0.25, "B0"),        # inside exactly 0.8 -> dropped (>=)
        ([[0, 0, 10, 10, 0.9], [0, 0, 10, 12.5, 0.8]], 0.25, "C3"),        # containment is checked before replacement
        ([[0, 0, 10, 10, 0.9], [0, 0, 12.5, 12.5, 0.8]], 0.25, "C3"),      # 0.64 inside: kept, and replaces the first
        ([[0, 0, 10, 10, 0.45], [20, 20, 30, 30, 0.39]], 0.25, "B0"),      # secondary threshold 0.4
        ([[0, 0, 10, 10, 0.45], [20, 20, 30, 30, 0.4]], 0.25, "B0"),
        ([[0, 0, 10, 10, 0.45], [20, 20, 30, 30, 0.42]], 0.5, "B0"),      # all below the slider: nothing kept
        ([[5, 5, 5, 50, 0.9], [0, 0, 100, 100, 0.8]], 0.25, "C3"),         # zero-area box: inside() = 0
        ([[0, 0, 100, 100, 0.9], [5, 5, 5, 50, 0.8]], 0.25, "B0"),
        ([[i * 50.0, 0, i * 50.0 + 40, 40, 0.9 - 0.05 * i] for i in range(7)], 0.25, "B0"),   # max 4 kept
        ([[0, 0, 448, 358.4, 0.9], [100, 100, 150, 150, 0.8]], 0.25, "B0"),  # at the frame-fill boundary
        ([[0, 0, 448, 358.3, 0.9], [100, 100, 150, 150, 0.8]], 0.25, "B0"),
        ([[0, 0, 448, 358.4, 0.9], [100, 100, 150, 150, 0.8]], 0.25, "C4a"),
        ([[100, 100, 150, 150, 0.9], [0, 0, 448, 358.4, 0.8]], 0.25, "C4a"),  # guard at the boundary
        ([[100, 100, 150, 150, 0.9], [0, 0, 448, 358.3, 0.8]], 0.25, "C4a"),
    ]
    cases = []
    for c, p, tn in hand:
        cases.append(dict(cands=[[float(v) for v in x] for x in c], primary_thr=p, tuning=_tjson(T[tn]), max=4, name=tn))
    tun_pool = list(T.values()) + [
        BoxTuning(containment=0.5, contain_outer_ratio=0.8), BoxTuning(contain_exempt_fill=0.5, contain_outer_ratio=0.6),
        BoxTuning(secondary_floor=0.5, contain_exempt_fill=1.01, contain_outer_ratio=0.8),
        BoxTuning(secondary_offset=0.0, secondary_floor=0.0, contain_outer_ratio=1.2),
        BoxTuning(containment=0.9, contain_exempt_fill=2.0), BoxTuning(secondary_offset=0.3, secondary_floor=0.2)]
    for r in range(n_random):
        t = tun_pool[r % len(tun_pool)]
        cases.append(dict(cands=_random_cands(rng, size), primary_thr=float(rng.choice([0.0, 0.1, 0.25, 0.25, 0.4, 0.6])),
                          tuning=_tjson(t), max=4, name="random"))
    sym_pool = [T["C3"], T["C4a"], BoxTuning(contain_outer_ratio=0.6), BoxTuning(containment=0.5, contain_outer_ratio=1.0)]
    for r in range(n_targeted):                           # parts first, then a box around them (often frame-filling)
        cases.append(dict(cands=_targeted_cands(rng, size), primary_thr=float(rng.choice([0.0, 0.25, 0.25, 0.4])),
                          tuning=_tjson(sym_pool[r % len(sym_pool)]), max=4, name="targeted"))
    for c in cases:
        a = np.array(c["cands"], np.float64)
        assert np.all(np.diff(a[:, 4]) <= 0), "cands must be best first"
        tt = BoxTuning(**c["tuning"])
        c["expect"] = organize(a[:, :4], a[:, 4], c["primary_thr"], tt, size, c["max"])
    return cases


def _tjson(t: BoxTuning) -> dict:
    return {k: getattr(t, k) for k in ("secondary_offset", "secondary_floor", "containment", "contain_exempt_fill",
                                       "contain_outer_ratio")}


def _random_cands(rng, size) -> list:
    """2-8 candidates: a plant box (sometimes frame-filling) with parts inside, neighbours and clutter."""
    out = []
    n = int(rng.integers(2, 9))
    big = rng.random() < 0.7
    if big:
        if rng.random() < 0.4:
            x0, y0 = rng.uniform(0, 30, 2)
            x1, y1 = rng.uniform(size - 30, size, 2)
        else:
            x0, y0 = rng.uniform(0, size * 0.5, 2)
            x1, y1 = x0 + rng.uniform(60, size - x0), y0 + rng.uniform(60, size - y0)
        out.append([x0, y0, min(x1, size), min(y1, size)])
    while len(out) < n:
        u = rng.random()
        if out and u < 0.55:                              # a part inside (or mostly inside) an earlier box
            p = out[int(rng.integers(len(out)))]
            w, h = p[2] - p[0], p[3] - p[1]
            fw, fh = rng.uniform(0.1, 0.9, 2)
            x0 = p[0] + rng.uniform(-0.1, 1 - fw) * w
            y0 = p[1] + rng.uniform(-0.1, 1 - fh) * h
            out.append([x0, y0, x0 + fw * w, y0 + fh * h])
        elif out and u < 0.75:                            # a box around an earlier one
            p = out[int(rng.integers(len(out)))]
            g = rng.uniform(0, 80, 4)
            out.append([p[0] - g[0], p[1] - g[1], p[2] + g[2], p[3] + g[3]])
        else:
            x0, y0 = rng.uniform(0, size - 20, 2)
            out.append([x0, y0, x0 + rng.uniform(10, size - x0), y0 + rng.uniform(10, size - y0)])
    b = np.clip(np.round(np.array(out), 1), 0, size)
    s = np.sort(np.round(rng.uniform(0.15, 0.95, len(b)), 3))[::-1]
    if rng.random() < 0.2:                                # a near-tie the symmetric ratio has to separate
        s[min(1, len(s) - 1)] = np.round(s[0] * rng.choice([0.8, 0.79, 0.81, 1.0]), 3)
        s = np.sort(s)[::-1]
    order = rng.permutation(len(b)) if rng.random() < 0.5 else np.arange(len(b))   # who is scored first varies
    b = b[order]
    return [[float(v) for v in row] + [float(sc)] for row, sc in zip(b, s)]


def _targeted_cands(rng, size) -> list:
    """1-3 parts scored first, then a box holding them (frame-filling half the time) at 0.6-1.05 x their score,
    then clutter: the symmetric replacement and its frame-fill guard."""
    parts = []
    for _ in range(int(rng.integers(1, 4))):
        x0, y0 = rng.uniform(60, size - 160, 2)
        parts.append([x0, y0, x0 + rng.uniform(20, 100), y0 + rng.uniform(20, 100)])
    p = np.array(parts)
    if rng.random() < 0.5:
        outer = [rng.uniform(0, 20), rng.uniform(0, 20), size - rng.uniform(0, 20), size - rng.uniform(0, 20)]
    else:
        outer = [p[:, 0].min() - rng.uniform(0, 40), p[:, 1].min() - rng.uniform(0, 40),
                 p[:, 2].max() + rng.uniform(0, 40), p[:, 3].max() + rng.uniform(0, 40)]
    clutter = [[x, y, x + rng.uniform(20, 120), y + rng.uniform(20, 120)] for x, y in rng.uniform(0, size - 130, (int(rng.integers(0, 3)), 2))]
    b = np.clip(np.round(np.array(parts + [outer] + clutter, np.float64), 1), 0, size)
    s = np.round(np.sort(rng.uniform(0.45, 0.95, len(parts)))[::-1], 3).tolist()
    s.append(round(float(s[-1] * rng.choice([0.6, 0.79, 0.8, 0.81, 0.9, 1.0])), 3))
    s += np.round(np.sort(rng.uniform(0.15, min(s), len(clutter)))[::-1], 3).tolist()
    s = np.minimum.accumulate(np.array(s)).tolist()                     # best first
    return [[float(v) for v in row] + [float(sc)] for row, sc in zip(b, s)]


def write_parity_fixture(path: Path, **kw) -> dict:
    cases = parity_cases(**kw)
    doc = {"size": SIZE, "note": "D-051 BoxRules.organize parity: written by transferner.eval.box_rules parity; "
           "expect = indices into cands of the kept boxes, in kept order (float32 arithmetic as Live.kt)",
           "cases": cases}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=None, separators=(",", ":")) + "\n")
    return doc


# ------------------------------------------------------------------------------------------ INT8 app graph
def decode_app(reg: np.ndarray, side: dict) -> np.ndarray:
    """Detections.decode (Kotlin) in float32: box-coder deltas (A, 4) -> xyxy pixels clamped to the frame."""
    an = np.asarray(side["anchors"], F)
    wx, wy, ww, wh = (F(v) for v in side["box_coder"]["weights"])
    clip, s = F(side["box_coder"]["clip"]), F(side["size"])
    aw, ah = an[:, 2] - an[:, 0], an[:, 3] - an[:, 1]
    cx, cy = an[:, 0] + F(0.5) * aw, an[:, 1] + F(0.5) * ah
    dx, dy = reg[:, 0] / wx, reg[:, 1] / wy
    dw, dh = np.minimum(reg[:, 2] / ww, clip), np.minimum(reg[:, 3] / wh, clip)
    pcx, pcy = dx * aw + cx, dy * ah + cy
    pw, ph = np.exp(dw) * aw, np.exp(dh) * ah
    out = np.stack([pcx - F(0.5) * pw, pcy - F(0.5) * ph, pcx + F(0.5) * pw, pcy + F(0.5) * ph], 1)
    return np.clip(out, F(0), s).astype(F)


def int8_dump(root: Path, tflite: Path, paths: list, threads: int = 4, log=print) -> dict:
    """Run the bundle's INT8 detector (LiteRT CPU interpreter; export venv) on photos, preprocessed as the float
    dumps (decode RGB, Resize((448, 448), antialias), /255, mean/std, then the input quantization), and return
    the app's candidate list per photo (top objectness_topk anchors, greedy NMS > nms_iou, first 100) plus the
    INT8 presence (top-5 softmax mass of image_logits)."""
    from ai_edge_litert.interpreter import Interpreter
    from torchvision.io import ImageReadMode, decode_image
    from torchvision.transforms import v2
    side = json.loads(tflite.with_suffix(".json").read_text())
    size = side["size"]
    it = Interpreter(model_path=str(tflite), num_threads=threads)
    it.allocate_tensors()
    run = it.get_signature_runner(side["signature"])
    ind = side["input"]
    mean = np.asarray(side["mean"], F).reshape(1, 3, 1, 1)
    std = np.asarray(side["std"], F).reshape(1, 3, 1, 1)
    o = side["outputs"]
    deq = lambda a, q: (a.astype(F) - F(q["zero_point"])) * F(q["scale"]) if q["dtype"].startswith("int") else a.astype(F)
    rs = v2.Resize((size, size), antialias=True)
    pp = side["postprocess"]
    I, S_, B_, pres = [], [], [], np.zeros(len(paths), F)
    t0 = time.time()
    for k, p in enumerate(paths):
        x = rs(decode_image(str(root / p), mode=ImageReadMode.RGB)).numpy()[None].astype(F) / F(255)
        x = (x - mean) / std
        if ind["dtype"].startswith("int"):
            info = np.iinfo(ind["dtype"])
            x = np.clip(np.round(x / F(ind["scale"])) + ind["zero_point"], info.min, info.max)
        r = run(**{ind["name"]: x.astype(ind["dtype"])})
        lg = deq(r[o["image_logits"]["name"]], o["image_logits"])[0]
        pr = np.exp(lg - lg.max())
        pres[k] = np.sort(pr / pr.sum())[-5:].sum()
        obj = deq(r[o["objectness"]["name"]], o["objectness"])[0]
        box = decode_app(deq(r[o["boxes"]["name"]], o["boxes"])[0].reshape(-1, 4), side)
        top = np.argsort(-obj, kind="stable")[:pp["objectness_topk"]]
        keep = top[nms(box[top], pp["nms_iou"], 100)]
        I.append(np.full(len(keep), k)); S_.append(obj[keep]); B_.append(box[keep])
        if (k + 1) % 1000 == 0:
            log(f"  int8 {k + 1:,}/{len(paths):,} ({time.time() - t0:.0f} s)")
    return dict(img=np.concatenate(I), score=np.concatenate(S_).astype(F), box=np.concatenate(B_).astype(F), presence=pres,
                path=np.asarray(paths))


def int8_sets(root: Path, base_t: BoxTuning, int8_npz: str, val: EvalSet | None = None) -> dict[str, EvalSet]:
    """The val v1/rebox slice and its scenes twice: float (the GPU dump, float gate) and INT8 (this graph's
    candidates and gate), on the photos the INT8 dump covers (its first k photos of the slice). `val` is the
    already loaded val v1/rebox set (photo_sets(..., v1rebox_only=True)["real"]), if any."""
    if val is None:
        val = photo_sets(root, "val", "ops/dets_d046_val.npz", None, base_t, v1rebox_only=True)["real"]
    z = np.load(root / int8_npz)
    tt = target_table(root, "val")
    ph = tt[tt.v1rebox].drop_duplicates("k").sort_values("k").reset_index(drop=True)
    n8 = len(z["presence"])
    assert np.array_equal(ph.path.to_numpy()[:n8], z["path"]), "INT8 dump photos are not the slice's first photos"
    first = np.arange(val.n) < n8
    fl = subset(val, first, "val_real_v1rebox_float")
    q = EvalSet("val_real_v1rebox_int8", n8, dict(img=z["img"], score=z["score"], box=z["box"]), fl.gt_img, fl.gt_box,
                fl.gt_prompt, fl.ign_img, fl.ign_box, z["presence"] >= base_t.presence_boxes)
    sc = (ph.scene_k.to_numpy() >= 0)[:n8]
    return {"real_float": fl, "real_int8": q, "scene_float": subset(fl, sc, "val_scene_float"),
            "scene_int8": subset(q, sc, "val_scene_int8")}


# ------------------------------------------------------------------------------------------ two checkpoints (compare)
def presence_npz(path: Path, split: str) -> pd.Series:
    """presence() from any cached whole-frame logits file: eval/detector_prior writes image_logits.npz for best.pt
    and image_logits_<stem>.npz for --ckpt <stem>.pt."""
    z = np.load(path)
    lg = z[f"{split}_logits"]
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return pd.Series(np.sort(p, 1)[:, -5:].sum(1), index=z[f"{split}_path"])


def compare_photo_sets(root: Path, split: str, dets: str, t: BoxTuning, model: str = "mnv4_live_d046",
                       gate_npz: str = "", all_real: bool = False) -> dict[str, EvalSet]:
    """One checkpoint's sets for `compare`, as `select` builds them: the real-photo v1/rebox slice and the scenes of a
    dump_val.py npz (and, with all_real, every real photo of the split). Targets, rejects and the target order come
    from `model`'s target table (the dump must match it: photo_sets asserts so). The presence gate is `model`'s
    cached float logits unless gate_npz names the checkpoint's own (eval/detector_prior --ckpt)."""
    s = photo_sets(root, split, dets, None, t, model, v1rebox_only=False)
    if gate_npz:
        tt = target_table(root, split, model)
        pres = presence_npz(root / gate_npz, split)
        for tag, kcol in (("real", "k"), ("scene", "scene_k")):
            ph = tt[tt[kcol] >= 0].drop_duplicates(kcol).sort_values(kcol)
            pr = pres.reindex(ph.path).to_numpy()
            assert not np.isnan(pr).any(), f"{gate_npz}: {tag} photos without cached logits"
            s[tag].gate = pr >= t.presence_boxes
    tt = target_table(root, split, model)
    v1 = tt[tt.k >= 0].drop_duplicates("k").sort_values("k").v1rebox.to_numpy()
    out = {"real_v1rebox": subset(s["real"], v1, f"{split}_real_v1rebox"), "scene": s["scene"]}
    if all_real:
        out["real_all"] = s["real"]
    return out


def same_photos(a: EvalSet, b: EvalSet) -> None:
    """Two checkpoints' sets must hold the same photos, targets and ignore regions (a paired comparison)."""
    assert a.n == b.n, f"{a.name}: {a.n} vs {b.n} photos"
    for f in ("gt_img", "ign_img"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f"{a.name}: {f} differs between the two dumps"
    # boxes: a dump made at another input size and rescaled to SIZE (dump_val --rescale) differs by float rounding
    # (3e-5 px at 640 -> 448), so equal within 0.01 px, then share A's arrays so both arms score the same targets
    for f in ("gt_box", "ign_box"):
        assert getattr(a, f).shape == getattr(b, f).shape and np.allclose(getattr(a, f), getattr(b, f), rtol=0, atol=0.01), \
            f"{a.name}: {f} differs between the two dumps"
        setattr(b, f, getattr(a, f))
    b.gt_area = a.gt_area
    assert (a.gt_prompt is None) == (b.gt_prompt is None)
    assert a.gt_prompt is None or np.array_equal(a.gt_prompt, b.gt_prompt), f"{a.name}: prompts differ"


COMPARE_METRICS = (("false_rect_per_photo", "drawn false rectangles per photo (Y1, default slider)"),
                   ("y1_false_bracket", "false 'fills the frame' brackets (Y1)"),
                   ("y1_hits", "hits (Y1; Open Images: human boxes)"), ("y1_ap", "app-rule AP50 (Y1; Open Images)"),
                   ("y2_false_rect_per_photo", "drawn false rectangles per photo (Y2, whole plants)"),
                   ("y2_hits", "whole-plant hits (Y2)"), ("y2_ap", "app-rule AP50 (Y2)"),
                   ("y2_hits_lt10", "whole-plant hits, < 10% of the frame"),
                   ("y2_hits_10to25", "whole-plant hits, 10-25%"), ("y2_hits_25to80", "whole-plant hits, 25-80%"),
                   ("y2_hits_ge80", "whole-plant hits, >= 80%"), ("y2_hits_lt25", "whole-plant hits, < 25%"),
                   # Y2a: 'a wildflower' ambiguous (mostly flower heads by eye), i.e. treated like a part
                   ("y2a_false_rect_per_photo", "drawn false rectangles per photo (Y2a, wildflower ambiguous)"),
                   ("y2a_hits", "whole-plant hits (Y2a)"), ("y2a_ap", "app-rule AP50 (Y2a)"),
                   ("y2a_hits_lt10", "whole-plant hits (Y2a), < 10% of the frame"),
                   ("y2a_hits_10to25", "whole-plant hits (Y2a), 10-25%"),
                   ("y2a_hits_25to80", "whole-plant hits (Y2a), 25-80%"),
                   ("y2a_hits_ge80", "whole-plant hits (Y2a), >= 80%"), ("y2a_hits_lt25", "whole-plant hits (Y2a), < 25%"),
                   ("y2a_hits_lt02", "whole-plant hits (Y2a), < 2%"), ("y2a_hits_02to10", "whole-plant hits (Y2a), 2-10%"),
                   # Y2t (D-053): Y2a with 'a tree' trunk slices (over 3x taller than wide) ambiguous too
                   ("y2t_false_rect_per_photo", "drawn false rectangles per photo (Y2t, Y2a + trunk slices ambiguous)"),
                   ("y2t_hits", "whole-plant hits (Y2t)"), ("y2t_ap", "app-rule AP50 (Y2t)"),
                   ("y2t_hits_lt02", "whole-plant hits (Y2t), < 2%"), ("y2t_hits_02to10", "whole-plant hits (Y2t), 2-10%"),
                   ("y2t_hits_lt10", "whole-plant hits (Y2t), < 10% of the frame"),
                   ("y2t_hits_lt25", "whole-plant hits (Y2t), < 25%"))


def compare_checkpoints(sets_a: dict[str, EvalSet], sets_b: dict[str, EvalSet], base_t: BoxTuning, slider: float,
                        n_boot: int | dict, rule: Rule | None = None, log=print) -> pd.DataFrame:
    """Checkpoint B against checkpoint A on the same photos, both under one app rule (B0: the bundle's tuning) at
    the default slider with the gate: one summarise() row per (set, arm), arm B's d_* columns being B - A with a
    paired photo-bootstrap 95% interval (the same resamples for both arms; seed 0 per set, as `select`). n_boot is
    an int or {set name: int}. Per-photo rates get their own d_ and interval columns."""
    rule = rule or Rule("B0")
    rows = []
    for name, ea in sets_a.items():
        eb = sets_b[name]
        same_photos(ea, eb)
        nb = n_boot.get(name, 2000) if isinstance(n_boot, dict) else n_boot
        t0 = time.time()
        W = photo_weights(ea.n, nb, np.random.default_rng(0))
        res = {arm: score_set(es, apply_rule(es, rule, base_t, "app", slider), apply_rule(es, rule, base_t, "ap"), W)
               for arm, es in (("A", ea), ("B", eb))}
        for arm, es in (("A", ea), ("B", eb)):
            row = dict(set=name, arm=arm, rule=rule.name, n_boot=nb, set_name=es.name)
            row.update({k: v for k, v in summarise(es, res[arm], res["A"], W).items() if k != "set"})
            for tag in ("y2", "y2a", "y2t"):
                for sname in [s_[0] for s_ in STRATA + FINE_STRATA] + ["lt25"]:
                    if f"{tag}_targets_{sname}" in res[arm]:
                        row[f"{tag}_targets_{sname}"] = res[arm][f"{tag}_targets_{sname}"]
            for k in ("y1_false_rect", "y2_false_rect", "y2a_false_rect", "y2t_false_rect"):
                if k not in row:
                    continue
                p = k.replace("_false_rect", "_false_rect_per_photo").replace("y1_", "")
                row[p] = row[k] / es.n
                for suf in ("", "_lo", "_hi"):
                    row[f"d_{p}{suf}"] = row[f"d_{k}{suf}"] / es.n
            rows.append(row)
        log(f"{name}: {ea.n:,} photos, {len(ea.gt_img):,} targets, gated A {0 if ea.gate is None else int((~ea.gate).sum())} "
            f"B {0 if eb.gate is None else int((~eb.gate).sum())}, {nb} resamples [{time.time() - t0:.0f} s]")
    return pd.DataFrame(rows)


def compare_report(df: pd.DataFrame) -> str:
    """The compare table: per set and metric, A, B and B - A [95% interval]."""
    lines = []
    for name, g in df.groupby("set", sort=False):
        a, b = g[g.arm == "A"].iloc[0], g[g.arm == "B"].iloc[0]
        lines.append(f"{name} ({int(a.photos):,} photos, {int(a.targets):,} targets)")
        lines.append(f"  {'':56s} {'A':>13s} {'B':>8s}  {'B - A [95% interval]':>30s}")
        for k, label in COMPARE_METRICS:
            if k not in g or pd.isna(a.get(k)):
                continue
            m = re.fullmatch(r"(y2[at]?)_hits(.*)", k)
            tk = f"{m[1]}_targets{m[2]}" if m else ""
            tot = f"/{int(a[tk]):,}" if tk in g and not pd.isna(a.get(tk)) else ""
            rate = k.endswith("_ap") or k.endswith("per_photo")
            f, fd = ((lambda v: f"{v:.4f}"), (lambda v: f"{v:+.4f}")) if rate else ((lambda v: f"{v:,.0f}"), (lambda v: f"{v:+,.0f}"))
            lines.append(f"  {label:56s} {f(a[k]) + tot:>13s} {f(b[k]):>8s}  {fd(b[f'd_{k}']):>8s} "
                         f"[{fd(b[f'd_{k}_lo'])}, {fd(b[f'd_{k}_hi'])}]")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ CLI
def main() -> None:
    from ..utils.config import data_root
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="D-051: pre-registered selection on val, then the chosen rule once on test")
    s.add_argument("--bundle", default="bundle/0.8/tuning.json")
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--out", default=str(REPO / "results/tables/box_rules_d051.csv"))
    s.add_argument("--skip-test", action="store_true")
    s.add_argument("--int8", default="ops/dets_d046_int8_valv1.npz",
                   help="INT8 dump (int8-dump) for the val_int8 confirmation rows; '' skips them")
    s.add_argument("--int8-rules", default="B0,C3,C4a,C1")
    p = sub.add_parser("parity", help="write the Kotlin/Python organize parity fixture")
    p.add_argument("--out", default=str(REPO / "tests/fixtures/box_rules_parity.json"))
    q = sub.add_parser("int8-dump", help="export venv: the bundle's INT8 detector on the first --limit photos of the "
                       "val v1/rebox slice (LiteRT CPU)")
    q.add_argument("--tflite", default="bundle/0.8/detector_rg.tflite")
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--threads", type=int, default=4)
    q.add_argument("--out", default="ops/dets_d046_int8_valv1.npz")
    c = sub.add_parser("int8-compare", help="rules on the INT8 dump against the float dump of the same photos")
    c.add_argument("--in", dest="inp", default="ops/dets_d046_int8_valv1.npz")
    c.add_argument("--rules", default="B0,C3,C4a")
    c.add_argument("--bundle", default="bundle/0.8/tuning.json")
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--out", default="")
    m = sub.add_parser("compare", help="two checkpoints' val dumps (dump_val.py, optionally dump_oi.py) under the app's "
                       "rules at the default slider with the gate, B - A with paired bootstrap intervals")
    m.add_argument("--a", required=True, help="checkpoint A's dump_val.py npz (relative to $TRANSFERNER_DATA)")
    m.add_argument("--b", required=True, help="checkpoint B's dump_val.py npz")
    m.add_argument("--oi-a", default="", help="checkpoint A's dump_oi.py npz (its _ignore.npz beside it)")
    m.add_argument("--oi-b", default="")
    m.add_argument("--oi-presence-a", default="", help="D-053: npz with checkpoint A's presence (top-5 whole-frame mass) "
                   "per Open Images photo of --split, in dump_oi order (key = split): adds an 'oi_gated' set, the app's gate")
    m.add_argument("--oi-presence-b", default="")
    m.add_argument("--gate-a", default="", help="A's cached whole-frame logits for the presence gate (eval/detector_prior; "
                   "default: --model's image_logits.npz, the same gate for both arms)")
    m.add_argument("--gate-b", default="")
    m.add_argument("--model", default="mnv4_live_d046", help="target table (labels) the dumps were made with")
    m.add_argument("--split", default="val")
    m.add_argument("--all-real", action="store_true", help="also every real photo of the split (val: 52,376; all labels)")
    m.add_argument("--rule", default="B0", help="app rule for both arms (d051_rules names; B0 = the bundle's tuning)")
    m.add_argument("--bundle", default="bundle/0.8/tuning.json")
    m.add_argument("--n-boot", type=int, default=2000)
    m.add_argument("--n-boot-all", type=int, default=500, help="resamples for --all-real (memory: photos x resamples x 8 B)")
    m.add_argument("--out", default="", help="CSV of the summarise() rows, arm A and B per set")
    args = ap.parse_args()
    if args.cmd == "parity":
        doc = write_parity_fixture(Path(args.out))
        print(f"{len(doc['cases'])} cases -> {args.out}")
        return
    root = data_root()
    if args.cmd == "int8-dump":
        tt = target_table(root, "val")
        paths = tt[tt.v1rebox].drop_duplicates("k").sort_values("k").path.tolist()
        paths = paths[:args.limit] if args.limit else paths
        t0 = time.time()
        d = int8_dump(root, root / args.tflite, paths, args.threads)
        np.savez_compressed(root / args.out, **d)
        print(f"{len(paths):,} photos, {time.time() - t0:.0f} s -> {args.out}")
        return
    base_t = BoxTuning.from_json(json.loads((root / args.bundle).read_text()))
    slider = app_slider_default()
    if args.cmd == "compare":
        print(f"bundle tuning {asdict(base_t)}; slider default {slider} (Prefs.kt); rule {args.rule}; "
              f"A {args.a} (gate {args.gate_a or args.model}), B {args.b} (gate {args.gate_b or args.model})", flush=True)
        sa = compare_photo_sets(root, args.split, args.a, base_t, args.model, args.gate_a, args.all_real)
        sb = compare_photo_sets(root, args.split, args.b, base_t, args.model, args.gate_b, args.all_real)
        if args.oi_a and args.oi_b:
            sa["oi"], sb["oi"] = oi_set(root, args.split, args.oi_a), oi_set(root, args.split, args.oi_b)
        elif args.oi_a or args.oi_b:
            raise SystemExit("--oi-a and --oi-b go together")
        if args.oi_presence_a and args.oi_presence_b and "oi" in sa:
            for s_, pth in ((sa, args.oi_presence_a), (sb, args.oi_presence_b)):
                pr = np.load(root / pth)[args.split]
                assert len(pr) == s_["oi"].n, f"{pth}: {len(pr)} presence values for {s_['oi'].n} Open Images photos"
                s_["oi_gated"] = replace(s_["oi"], name=s_["oi"].name + "_gated", gate=pr >= base_t.presence_boxes)
        nb = {k: (args.n_boot_all if k == "real_all" else args.n_boot) for k in sa}
        df = compare_checkpoints(sa, sb, base_t, slider, nb, d051_rules()[args.rule])
        df.insert(0, "split", args.split)
        df.insert(2, "dets", np.where(df.arm == "A", args.a, args.b))
        print(compare_report(df), flush=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            df.round(6).to_csv(args.out, index=False)
            print(f"-> {args.out}", flush=True)
        return
    if args.cmd == "int8-compare":
        rules = d051_rules()
        sets = int8_sets(root, base_t, args.inp)
        for k, es in sets.items():
            print(f"{es.name}: {es.n:,} photos, gated {int((~es.gate).sum())}", flush=True)
        df = evaluate(sets, {k: rules[k] for k in args.rules.split(",")}, base_t, slider, args.n_boot)
        df.insert(0, "split", np.where(df.set.str.endswith("_int8"), "val_int8", "val_float"))
        if args.out:
            df.round(6).to_csv(args.out, index=False)
        return
    print(f"bundle tuning {asdict(base_t)}; slider default {slider} (Prefs.kt)", flush=True)
    rules = d051_rules()
    val = photo_sets(root, "val", "ops/dets_d046_val.npz", "ops/dets_d046_val_pre.npz", base_t, v1rebox_only=True)
    sets = {"real": val["real"], "scene": val["scene"], "oi": oi_set(root, "val")}
    for k, es in sets.items():
        print(f"{es.name}: {es.n:,} photos, {len(es.gt_img):,} targets, gated {0 if es.gate is None else int((~es.gate).sum())}", flush=True)
    df = evaluate(sets, rules, base_t, slider, args.n_boot)
    df.insert(0, "split", "val")
    crit = criteria(df, "val_real_v1rebox", "val_scene", "oi_val")
    print(crit.to_string(index=False), flush=True)
    pick = choose(crit)
    print(f"chosen: {pick}; tuning.json: {json.dumps(tuning_snippet(rules[pick], base_t))}", flush=True)
    df = df.merge(crit[["rule", "passes", "fails", "false_rect_removed_per_photo"]], on="rule", how="left")
    df.loc[df.set == "oi_val", ["passes", "fails", "false_rect_removed_per_photo"]] = np.nan
    df.loc[df.set == "val_scene", ["passes", "fails", "false_rect_removed_per_photo"]] = np.nan
    df["chosen"] = df.rule == pick
    if not args.skip_test:
        names = ["B0"] + [r for r in ("C3", "C4a") if r != "B0"] + ([pick] if pick not in ("B0", "C3", "C4a") else [])
        test = photo_sets(root, "test", "ops/dets_d046.npz", None, base_t)
        tsets = {"real": test["real"], "scene": test["scene"], "oi": oi_set(root, "test")}
        dt = evaluate(tsets, {k: rules[k] for k in names}, base_t, slider, args.n_boot)
        dt.insert(0, "split", "test")
        dt["chosen"] = dt.rule == pick
        df = pd.concat([df, dt], ignore_index=True)
    if args.int8 and (root / args.int8).exists():
        # INT8 confirmation (reported, not used to select): the bundle graph's candidates and gate on the same
        # val photos. Only the INT8 sets are written; their float twins are the val rows above.
        s8 = int8_sets(root, base_t, args.int8, val["real"])
        names = [r for r in args.int8_rules.split(",") if r != "B0"]
        d8 = evaluate({k: s8[k] for k in ("real_int8", "scene_int8")}, {k: rules[k] for k in ["B0"] + names},
                      base_t, slider, args.n_boot)
        d8.insert(0, "split", "val_int8")
        d8["chosen"] = d8.rule == pick
        df = pd.concat([df, d8], ignore_index=True)
    elif args.int8:
        print(f"WARNING: no INT8 dump at {args.int8} (run int8-dump in the export venv): val_int8 rows left out", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(args.out, index=False)
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
