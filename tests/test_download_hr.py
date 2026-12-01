"""download_hr.py (2026-11-30: 1280 px copies of the boxed photos for the 640 px live detector), on synthetic
images (CPU, no data, no network):
  - layout: images/<xx>/<uuid>.jpg -> images_hr/<xx>/<uuid>.jpg; iNat "original" first, then "large";
  - resize: max side 1280, never upsampled, EXIF orientation handled exactly as download.Fetcher handles it
    (the stored copies are made here with the real Fetcher, on a faked HTTP session);
  - identity check: the same photo passes; rotation, flip, crop, another photo and an aspect change fail; the
    1 px rounding allowance; the raw-orientation fallback when the stored copy ignored EXIF;
  - fetch end to end: fallback to "large" on 404, skipped_small and rejects never write a file, accepted copies
    land under images_hr/ only;
  - manifest writer: parts, newest attempt wins, resume sets, and images_hr.parquet is the only manifest written;
  - queue: train -> val -> test -> unused, excluded dropped, round-robin across species, skipped_small from the
    manifest, one process per small host, lane plans within the connection budget."""
import io
from collections import namedtuple
from types import SimpleNamespace

import imagehash
import numpy as np
import pandas as pd
import pytest
import requests
from PIL import Image

from transferner.data import download as D
from transferner.data import download_hr as H

Item = namedtuple("Item", H.TODO_COLS)


def scene(w, h, seed=0):
    """Smooth random picture with some texture: phash-distinct per seed, stable under resizing."""
    rng = np.random.default_rng(seed)
    base = Image.fromarray(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    a = np.asarray(base).astype(np.int16) + rng.integers(-12, 12, (h, w, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def jpeg(im, orientation=None, quality=95):
    b = io.BytesIO()
    kw = {}
    if orientation:
        ex = Image.Exif()
        ex[0x0112] = orientation
        kw["exif"] = ex.tobytes()
    im.save(b, "JPEG", quality=quality, **kw)
    return b.getvalue()


class Resp:
    def __init__(self, status, body=b""):
        self.status_code, self.body = status, body
        self.raw = SimpleNamespace(stream=lambda n, decode_content=True: (body[i:i + n] for i in range(0, len(body), n)))

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def close(self):
        pass


class Sess:
    def __init__(self, routes):
        self.routes, self.seen = routes, []

    def get(self, url, **kw):
        self.seen.append(url)
        return Resp(*self.routes.get(url, (404, b"")))


INAT = "https://inaturalist-open-data.s3.amazonaws.com/photos/123/original.jpg"
LARGE = INAT.replace("/original.", "/large.")


def store(tmp_path, monkeypatch, uuid, large_bytes):
    """Make the stored 640 px copy exactly as production did: download.Fetcher on the iNat 'large' url."""
    monkeypatch.setattr(D, "session", lambda kind="api": Sess({LARGE: (200, large_bytes)}))
    r = D.Fetcher(tmp_path, 640, 92)(uuid, INAT)
    assert r["status"] == "ok", r
    return Item(uuid, INAT, r["path"], r["w"], r["h"], r["phash"], "train")


def large_of(orig: Image.Image, keep_exif_orientation=None):
    im = orig.copy()
    im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return jpeg(im, keep_exif_orientation, quality=85)


# ---------------------------------------------------------------- pure helpers

def test_layout_and_url_candidates():
    assert H.hr_rel_path("images/0a/abc.jpg") == "images_hr/0a/abc.jpg"
    with pytest.raises(ValueError):
        H.hr_rel_path("negatives/0a/abc.jpg")
    assert H.hr_url_candidates(INAT) == [("original", INAT), ("large", LARGE)]
    st = "https://static.inaturalist.org/photos/9/original.JPG"
    assert [k for k, _ in H.hr_url_candidates(st)] == ["original", "large"]
    for u in ("https://observation.org/photos/71782533.jpg", "https://bs.plantnet.org/image/o/342d24"):
        assert H.hr_url_candidates(u) == [("url", u)]
    assert H.new_session().headers["User-Agent"] == "transferner-research/0.1"


def test_resize_caps_at_1280_and_never_upsamples():
    for (w, h), want in (((2048, 1536), (1280, 960)), ((1536, 2048), (960, 1280)), ((900, 675), (900, 675)),
                         ((4000, 1000), (1280, 320))):
        im = Image.open(io.BytesIO(jpeg(scene(w, h))))
        assert H.resize_hr(im).size == want
    rgba = Image.new("RGBA", (1500, 1000), (10, 200, 30, 128))
    assert H.resize_hr(rgba).mode == "RGB"


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_exif_handling_matches_the_stored_pipeline(tmp_path, monkeypatch, orientation):
    orig = scene(2048, 1536, seed=orientation)
    it = store(tmp_path, monkeypatch, f"u{orientation}", large_of(orig, orientation))
    hr = H.resize_hr(Image.open(io.BytesIO(jpeg(orig, orientation))))
    assert max(hr.size) == 1280
    assert (hr.size[0] > hr.size[1]) == (it.w > it.h)                # same orientation as the stored copy
    chk = H.identity_check(hr, (it.w, it.h), it.phash)
    assert chk["ok"] and chk["phash_dist"] <= 2, chk


# ---------------------------------------------------------------- identity check

def test_identity_accepts_the_same_photo_through_jpeg():
    orig = scene(2048, 1536, seed=7)
    stored = orig.copy()
    stored.thumbnail((640, 640), Image.Resampling.LANCZOS)
    stored = Image.open(io.BytesIO(jpeg(stored, quality=92)))
    hr = H.resize_hr(Image.open(io.BytesIO(jpeg(orig))))
    chk = H.identity_check(hr, stored.size, imagehash.phash(stored))
    assert chk["ok"] and chk["aspect_diff"] < 1e-3 and chk["phash_dist"] <= 2, chk
    assert H.identity_check(hr, stored.size, str(imagehash.phash(stored)))["ok"]       # hex string, as stored


def test_identity_rejects_rotation_flip_crop_and_other_photos():
    orig = scene(1600, 1200, seed=3)
    stored = orig.resize((640, 480), Image.Resampling.LANCZOS)
    ref = imagehash.phash(stored)
    bad = {
        "rot90": orig.transpose(Image.Transpose.ROTATE_90),
        "rot180": orig.transpose(Image.Transpose.ROTATE_180),
        "mirror": orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "crop5%": orig.crop((80, 0, 1600, 1200)),
        "other": scene(1600, 1200, seed=4),
    }
    for name, im in bad.items():
        chk = H.identity_check(H.resize_hr(im), stored.size, ref)
        assert not chk["ok"], (name, chk)
    sq = scene(1200, 1200, seed=5)
    sq_st = sq.resize((640, 640), Image.Resampling.LANCZOS)
    chk = H.identity_check(H.resize_hr(sq.transpose(Image.Transpose.ROTATE_90)), sq_st.size, imagehash.phash(sq_st))
    assert chk["aspect_ok"] and not chk["ok"]                          # square: only the phash can catch it


def test_aspect_tolerance_and_rounding():
    assert H.aspect_check((1280, 960), (640, 480)) == (True, 0.0)
    assert H.aspect_check((1280, 962), (640, 480))[0]                  # 0.2 %
    assert not H.aspect_check((1280, 990), (640, 480))[0]              # 3 %
    ok, diff = H.aspect_check((1280, 81), (640, 41))                   # 2.5 % but only 1 px of rounding
    assert ok and diff > 0.01
    assert not H.aspect_check((1280, 90), (640, 41))[0]


# ---------------------------------------------------------------- fetch end to end

def test_fetch_falls_back_to_large_and_writes_only_under_images_hr(tmp_path, monkeypatch):
    orig = scene(2048, 1536, seed=11)
    it = store(tmp_path, monkeypatch, "aaa", large_of(orig))
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    stored_bytes = (tmp_path / it.path).read_bytes()
    f = H.HrFetcher(tmp_path, keep_rejects=0)
    sess = Sess({INAT: (200, jpeg(orig))})
    r = f(sess, it)
    assert r["status"] == "ok" and r["src_kind"] == "original" and (r["w_hr"], r["h_hr"]) == (1280, 960), r
    assert r["path_hr"] == H.hr_rel_path(it.path) and r["path_hr"].startswith("images_hr/")
    out = Image.open(tmp_path / r["path_hr"])
    assert out.format == "JPEG" and out.size == (1280, 960)
    after = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    assert set(after) - set(before) == {tmp_path / r["path_hr"]}
    assert (tmp_path / it.path).read_bytes() == stored_bytes            # stored copy untouched

    sess = Sess({LARGE: (200, large_of(orig))})                         # no original: use "large"
    r = f(sess, it._replace(uuid="aab"))
    assert sess.seen == [INAT, LARGE] and r["status"] == "ok" and r["src_kind"] == "large" and r["w_hr"] == 1024


def test_rejects_and_small_originals_never_write(tmp_path, monkeypatch):
    it = store(tmp_path, monkeypatch, "bbb", large_of(scene(2048, 1536, seed=12)))
    f = H.HrFetcher(tmp_path, keep_rejects=5)
    r = f(Sess({INAT: (200, jpeg(scene(2048, 1536, seed=13)))}), it)
    assert r["status"] == "rejected_mismatch" and r.get("path_hr") is None and "phash" in r["error"], r
    r2 = f(Sess({INAT: (200, jpeg(scene(2048, 1100, seed=12)))}), it)   # different framing
    assert r2["status"] == "rejected_mismatch" and "aspect" in r2["error"], r2
    r3 = f(Sess({INAT: (200, jpeg(scene(600, 450, seed=12)))}), it)
    assert r3["status"] == "skipped_small", r3
    r4 = f(Sess({}), it)
    assert r4["status"] == "failed" and "HTTPError" in r4["error"]
    assert not (tmp_path / "images_hr").exists()
    assert len(list((tmp_path / H.CACHE / "rejects").glob("*.jpg"))) == 1   # one uuid, kept for review


def test_raw_orientation_fallback_when_the_stored_copy_ignored_exif(tmp_path, monkeypatch):
    orig = scene(2048, 1536, seed=21)
    it = store(tmp_path, monkeypatch, "ccc", large_of(orig, None))     # 'large' lost the tag: stored sideways
    r = H.HrFetcher(tmp_path)(Sess({INAT: (200, jpeg(orig, 6))}), it)
    assert r["status"] == "ok" and r["orient"] == "raw:6" and (r["w_hr"], r["h_hr"]) == (1280, 960), r


# ---------------------------------------------------------------- manifest writer

def test_parts_merge_resume_and_manifest(tmp_path):
    w = H.PartWriter(tmp_path / H.CACHE, "1-1")
    w.add({"uuid": "a", "status": "failed", "error": "Timeout", "t": 1.0})
    w.add({"uuid": "b", "status": "skipped_small", "src_w": 600, "src_h": 400, "t": 1.0})
    w.add({"uuid": "c", "status": "rejected_mismatch", "phash_dist": 19, "w_hr": 1280, "h_hr": 960, "t": 1.0})
    assert w.flush() == 3 and w.flush() == 0
    w2 = H.PartWriter(tmp_path / H.CACHE, "0-2")                        # sorts first by name, newer by t
    w2.add({"uuid": "a", "status": "ok", "path_hr": "images_hr/aa/a.jpg", "w_hr": 1280, "h_hr": 853,
            "phash_dist": 0, "t": 2.0})
    w2.add({"uuid": "d", "status": "failed", "error": "HTTPError: 500", "t": 2.0})
    w2.flush()
    m = H.merge_parts(tmp_path / H.CACHE)
    assert len(m) == 4 and m.set_index("uuid").status.to_dict() == {
        "a": "ok", "b": "skipped_small", "c": "rejected_mismatch", "d": "failed"}
    assert H.done_uuids(tmp_path / H.CACHE, retry_failed=True) == {"a", "b", "c"}
    assert H.done_uuids(tmp_path / H.CACHE, retry_failed=False) == {"a", "b", "c", "d"}

    (tmp_path / "manifests").mkdir(exist_ok=True)
    (tmp_path / "manifests/images.parquet").write_bytes(b"sentinel")
    df = H.write_manifest(tmp_path)
    assert (tmp_path / "manifests/images.parquet").read_bytes() == b"sentinel"
    assert sorted(p.name for p in (tmp_path / "manifests").iterdir()) == ["images.parquet", "images_hr.parquet"]
    got = pd.read_parquet(tmp_path / H.MANIFEST).set_index("uuid")
    assert list(got.reset_index().columns) == [c for c in H.COLUMNS if c != "t"]
    assert got.loc["a", "path_hr"] == "images_hr/aa/a.jpg" and got.loc["a", "w_hr"] == 1280
    assert got.loc[["b", "c", "d"], "path_hr"].isna().all()
    assert got.loc["c", "phash_dist"] == 19 and str(got.w_hr.dtype) == "Int64"
    assert len(df) == 4


# ---------------------------------------------------------------- queue

def test_queue_order_skips_and_sharding(tmp_path):
    (tmp_path / "manifests").mkdir()
    S3 = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/original.jpg"
    rows, boxes = [], []
    splits = {"t1": "test", "v1": "val", "x1": "excluded", "n1": "unused"}
    for k in range(6):
        for cls in (0, 1):
            u = f"tr{cls}{k}"
            splits[u] = "train"
    for u, s in splits.items():
        url = (S3.format(u) if u != "v1" else "https://observation.org/photos/1.jpg")
        ow, oh = (600, 400) if u == "tr02" else (1024, 683)            # tr02: original <= 640, no gain
        rows.append({"uuid": u, "class_idx": int(u[2]) if u.startswith("tr") else 0, "url": url,
                     "path": f"images/00/{u}.jpg", "orig_w": ow, "orig_h": oh, "w": 640, "h": 427,
                     "phash": "0" * 16})
        boxes += [{"uuid": u, "split": s}] * 2                         # several boxes per photo
    rows.append({"uuid": "nobox", "class_idx": 0, "url": S3.format("nobox"), "path": "images/00/nobox.jpg",
                 "orig_w": 1024, "orig_h": 683, "w": 640, "h": 427, "phash": "0" * 16})
    pd.DataFrame(rows).to_parquet(tmp_path / "manifests/images.parquet")
    pd.DataFrame(boxes).to_parquet(tmp_path / "manifests/boxes_v3.parquet")

    q = H.build_queue(tmp_path)
    assert "x1" not in set(q.uuid) and "nobox" not in set(q.uuid) and len(q) == 15
    order = q.split.map(H.SPLIT_ORDER).tolist()
    assert order == sorted(order) and q.split.iloc[-1] == "unused"
    tr = q[q.split == "train"]
    assert tr.class_idx.tolist()[:4] == [0, 1, 0, 1]                    # round-robin across species

    todo, skips = H.pending(tmp_path, retry_failed=False, only=None, limit=0)
    assert [s["uuid"] for s in skips] == ["tr02"] and "tr02" not in set(todo.uuid)
    assert list(todo.columns) == H.TODO_COLS

    shard = H.shard_assign(todo, 4)
    obs = todo.url.str.contains("observation")
    assert shard[obs].nunique() == 1                                    # a small host stays in one process
    plan = H.lane_plan(["observation.org", "bs.plantnet.org", H.S3], 2, H.S3)
    assert plan == [["bs.plantnet.org", H.S3], ["observation.org", H.S3]]
    assert H.lane_plan([H.S3], 2, H.S3) == [[H.S3], [H.S3]]

    only = {"t1", "v1"}
    todo2, _ = H.pending(tmp_path, retry_failed=False, only=only, limit=0)
    assert set(todo2.uuid) == only
