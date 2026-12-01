"""High-resolution copies of the detector's boxed photos (2026-11-30, for the 640 px live detector).

The stored copies (images/, images.store_max_side 640) are upsampled once the detector input passes ~640 px.
This fetches the largest version each source serves, resizes it to a max side of 1280 (JPEG quality 92, EXIF
orientation applied exactly as download.Fetcher does), and writes images_hr/<xx>/<uuid>.jpg, mirroring the
stored images/<xx>/<uuid>.jpg. Nothing under images/, no existing manifest and no training input is touched:
the only outputs are images_hr/, cache/download_hr/ and manifests/images_hr.parquet.

Sources
  iNaturalist (open-data S3, static): the manifest url names "original", but download.py fetched "large"
    (1024 px) and recorded ITS size as orig_w/orig_h. Originals are 2048 px for ~95%. Fetch "original",
    fall back to "large" on 403/404.
  observation.org, Pl@ntNet (/image/o/): the stored url is already the largest served (~1000 / ~900 px).
Photos whose original long side is <= 640 gain nothing: recorded as skipped_small, without a fetch when the
manifest already shows it (iNat "large" is min(original, 1024), so large <= 640 means original <= 640).

Identity check (every copy, before it is accepted): the aspect ratio must match the stored copy within 1%
(or within 1 px of rounding at the stored size), and phash(high-res copy resized to the stored w x h) must be
within 6 bits of phash(stored file), the same imagehash.phash as images.parquet. Boxes are stored as fractions
of the image, so an accepted copy reuses them unchanged. If the EXIF-transposed copy fails and the file has an
EXIF orientation tag, the raw orientation is tried too (the stored copy is what the boxes were drawn on).
Rejects are recorded as rejected_mismatch and never written to images_hr/ (a few are kept, at the stored
size, under cache/download_hr/rejects/ for review).

Queue: boxes_v3 photos found in images.parquet; split order train, val, test, then unused (excluded is left
out); round-robin across species within a split, so a partial run already covers every species.

Connections: `--procs P --lanes L`. A lane is one thread with one HTTP connection, bound to one host at a
time (its session is closed when it changes host), so at most P*L connections are ever open. Each small host
(observation.org, Pl@ntNet, static.inaturalist.org) gets one lane; when it is done that lane joins the S3 work.
Bandwidth: this job's own total cap (cache/download_hr/bandwidth.json, re-read every 2 s, default 40 MB/s)
and the project-wide cap shared with the other download jobs (download.BandwidthShare). New fetches pause while
MemAvailable < 12 GB; the run drains and stops when free disk < 150 GB.

Progress: cache/download_hr/part-*.parquet, so re-running resumes (ok / skipped_small / rejected_mismatch are
final; failed is retried by later passes or --retry-failed). manifests/images_hr.parquet is merged from the
parts every --merge-every minutes and at the end (atomic replace).

  python -m transferner.data.download_hr --procs 4 --lanes 2          # full run (see scripts/ for the detached launch)
  python -m transferner.data.download_hr --only-uuids f.txt --procs 1 --lanes 4   # smoke run on a list
  python -m transferner.data.download_hr --merge-only
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import urlparse

import imagehash
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..utils.config import data_root, load
from .download import BandwidthShare, RateLimiter, shard_of

Image.MAX_IMAGE_PIXELS = 200_000_000

UA = "transferner-research/0.1"          # generic, no contact details
HR_MAX_SIDE = 1280
SMALL_SIDE = 640                          # originals at or below this gain nothing over the stored copy
MAX_ASPECT = 0.01                         # relative aspect-ratio tolerance
MAX_PHASH = 6                             # = configs/data.yaml leakage.phash_hamming_max
MAX_BYTES = 40 * 2**20
MIN_AVAIL_GB = 12                         # pause new fetches below this MemAvailable (shared box)
MIN_FREE_GB = 150                         # drain and stop below this much free disk
DEFAULT_MBPS = 40.0                       # this job's own payload cap, MB/s, all processes together
DEAD_HOST_AFTER = 60                      # answered attempts with zero successes -> skip that host this run
KEEP_REJECTS = 200                        # per process, at the stored size, for review
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2, "unused": 3}

CACHE = "cache/download_hr"
OWN_BW_FILE = f"{CACHE}/bandwidth.json"
MANIFEST = "manifests/images_hr.parquet"
FINAL = ("ok", "skipped_small", "rejected_mismatch")
COLUMNS = ["uuid", "path_hr", "w_hr", "h_hr", "status", "phash_dist", "aspect_diff", "orient", "src_kind",
           "src_w", "src_h", "bytes_src", "bytes_hr", "phash_hr", "split", "error", "t"]
NUMERIC = {"w_hr", "h_hr", "phash_dist", "aspect_diff", "src_w", "src_h", "bytes_src", "bytes_hr", "t"}
TODO_COLS = ["uuid", "url", "path", "w", "h", "phash", "split"]


# ---------------------------------------------------------------- pure helpers (unit-tested)

def host_of(url: str) -> str:
    return urlparse(url).netloc


def hr_rel_path(path: str) -> str:
    """images/<xx>/<uuid>.jpg -> images_hr/<xx>/<uuid>.jpg (the stored layout, under a new root)."""
    if not path.startswith("images/"):
        raise ValueError(f"unexpected stored path {path!r}")
    return "images_hr/" + path[len("images/"):]


def hr_url_candidates(url: str) -> list[tuple[str, str]]:
    """(kind, url) to try in order: the largest version first."""
    if "inaturalist" in host_of(url):
        for size in ("original", "large", "medium", "small"):
            tok = f"/{size}."
            if tok in url:
                return [("original", url.replace(tok, "/original.")), ("large", url.replace(tok, "/large."))]
    return [("url", url)]


def resize_hr(im: Image.Image, max_side: int = HR_MAX_SIDE, transpose: bool = True) -> Image.Image:
    """Decode -> (EXIF transpose) -> RGB -> thumbnail(max_side), as download.Fetcher does at store_max_side.

    Never upsamples. For JPEG, draft() decodes at 1/2..1/8 scale but never below max_side."""
    if im.format == "JPEG":
        im.draft("RGB", (max_side, max_side))
    if transpose:
        im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


def exif_orientation(im: Image.Image) -> int:
    try:
        return int(im.getexif().get(0x0112, 1) or 1)
    except Exception:                                           # noqa: BLE001 - broken EXIF = no tag
        return 1


def aspect_check(wh_hr: tuple[int, int], wh_st: tuple[int, int], tol: float = MAX_ASPECT) -> tuple[bool, float]:
    """Same aspect ratio within tol (relative), or within 1 px of rounding at the stored size."""
    (W, H), (w, h) = wh_hr, wh_st
    diff = abs((W / H) / (w / h) - 1.0)
    rounding = abs(H * w / W - h) <= 1.0 or abs(W * h / H - w) <= 1.0
    return bool(diff <= tol or rounding), float(diff)


def phash_at(im: Image.Image, size: tuple[int, int]) -> imagehash.ImageHash:
    """phash of `im` resized to the stored copy's size."""
    if im.size != tuple(size):
        im = im.resize(tuple(size), Image.Resampling.LANCZOS)
    return imagehash.phash(im)


def identity_check(hr: Image.Image, stored_size: tuple[int, int], stored_phash,
                   max_dist: int = MAX_PHASH, tol: float = MAX_ASPECT) -> dict:
    """Is `hr` the same picture, same framing and orientation, as the stored copy?

    stored_phash: imagehash.ImageHash or its hex string (images.parquet's phash column)."""
    ok_ar, diff = aspect_check(hr.size, stored_size, tol)
    if isinstance(stored_phash, str):
        stored_phash = imagehash.hex_to_hash(stored_phash)
    ph = phash_at(hr, stored_size)
    dist = int(ph - stored_phash)
    return {"ok": ok_ar and dist <= max_dist, "aspect_ok": ok_ar, "aspect_diff": diff,
            "phash_dist": dist, "phash_hr": str(ph)}


# ---------------------------------------------------------------- manifest / parts (unit-tested)

class PartWriter:
    """Buffers result rows and writes cache parts (part-<tag>-<n>.parquet), atomically."""

    def __init__(self, cache: Path, tag: str):
        self.cache, self.tag, self.n = cache, tag, 0
        self.buf: list[dict] = []
        self.lock = threading.Lock()
        cache.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        with self.lock:
            self.buf.append(row)

    def flush(self) -> int:
        with self.lock:
            rows, self.buf = self.buf, []
        if not rows:
            return 0
        df = pd.DataFrame(rows).reindex(columns=COLUMNS)
        for c in COLUMNS:                                           # fixed schema: parts always concatenate
            df[c] = df[c].astype("float64") if c in NUMERIC else df[c].astype("string")
        dst = self.cache / f"part-{self.tag}-{self.n:06d}.parquet"
        tmp = dst.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(dst)
        self.n += 1
        return len(rows)


def merge_parts(cache: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """All results so far, one row per uuid: the newest attempt (by its time t) wins."""
    parts = sorted(cache.glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame(columns=columns or COLUMNS)
    cols = None if columns is None else list(dict.fromkeys(["uuid", *columns, "t"]))
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in parts], ignore_index=True)
    df = df.sort_values("t", kind="stable").drop_duplicates("uuid", keep="last").reset_index(drop=True)
    return df if columns is None else df[columns]


def write_manifest(root: Path) -> pd.DataFrame:
    """manifests/images_hr.parquet from the parts (atomic replace). Never writes anything else."""
    df = merge_parts(root / CACHE).reindex(columns=COLUMNS)
    df.loc[(df.status != "ok").fillna(True).astype(bool), "path_hr"] = None
    for c in ("w_hr", "h_hr", "phash_dist", "src_w", "src_h", "bytes_src", "bytes_hr"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    dst = root / MANIFEST
    assert dst.name == "images_hr.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    df.drop(columns=["t"]).to_parquet(tmp, index=False)
    tmp.replace(dst)
    return df


def done_uuids(cache: Path, retry_failed: bool = True) -> set:
    """uuids not to fetch again: final statuses always, failed ones too unless retry_failed."""
    d = merge_parts(cache, columns=["uuid", "status"])
    keep = d.status.isin(FINAL) if retry_failed else d.status.notna()
    return set(d.loc[keep, "uuid"])


# ---------------------------------------------------------------- queue

def build_queue(root: Path) -> pd.DataFrame:
    """Boxed photos in download order, with the manifest's stored size/phash and the original long side."""
    import pyarrow.dataset as ds

    bx = pd.read_parquet(root / "manifests/boxes_v3.parquet", columns=["uuid", "split"]).drop_duplicates("uuid")
    bx = bx[bx.split.isin(SPLIT_ORDER)]
    cols = ["uuid", "class_idx", "url", "path", "orig_w", "orig_h", "w", "h", "phash"]
    tab = ds.dataset(root / "manifests/images.parquet").to_table(
        columns=cols, filter=ds.field("uuid").isin(bx.uuid.tolist()))
    q = bx.merge(tab.to_pandas(), on="uuid", how="inner")
    q["orig_long"] = np.maximum(q.orig_w, q.orig_h)
    q["host"] = q.url.map(host_of)
    q["s_order"] = q.split.map(SPLIT_ORDER)
    q = q.sort_values(["s_order", "class_idx", "uuid"], kind="stable")
    q["rr"] = q.groupby(["s_order", "class_idx"]).cumcount()          # round-robin across species
    q = q.sort_values(["s_order", "rr", "class_idx"], kind="stable").reset_index(drop=True)
    return q.drop(columns=["rr", "s_order"])


def skipped_rows(q: pd.DataFrame) -> list[dict]:
    t = time.time()
    return [{"uuid": u, "status": "skipped_small", "src_kind": "manifest", "src_w": w, "src_h": h, "split": s,
             "error": f"original long side {int(max(w, h))} <= {SMALL_SIDE} (manifest)", "t": t}
            for u, w, h, s in zip(q.uuid, q.orig_w, q.orig_h, q.split)]


# ---------------------------------------------------------------- fetching

def new_session(retries: bool = True) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=2, connect=1, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET", "HEAD"), respect_retry_after_header=True) if retries else 0
    ad = HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1)   # one connection per lane
    s.mount("https://", ad)
    s.mount("http://", ad)
    s.headers["User-Agent"] = UA
    return s


def read_body(r, limiter: RateLimiter | None) -> bytes:
    chunks, size = [], 0
    for chunk in r.raw.stream(65536, decode_content=True):
        if limiter is not None:
            limiter.consume(len(chunk))
        size += len(chunk)
        if size > MAX_BYTES:
            raise ValueError("too large")
        chunks.append(chunk)
    return b"".join(chunks)


def get_largest(sess: requests.Session, url: str, limiter: RateLimiter | None) -> tuple[str, bytes]:
    cands = hr_url_candidates(url)
    for i, (kind, u) in enumerate(cands):
        r = sess.get(u, timeout=(10, 60), stream=True)
        try:
            if r.status_code in (403, 404) and i + 1 < len(cands):
                continue
            r.raise_for_status()
            return kind, read_body(r, limiter)
        finally:
            r.close()
    raise RuntimeError("no candidate url")                       # unreachable


class HrFetcher:
    """One photo: fetch the largest version, resize to 1280, identity-check against the stored copy, write."""

    def __init__(self, root: Path, max_side: int = HR_MAX_SIDE, quality: int = 92,
                 limiter: RateLimiter | None = None, keep_rejects: int = KEEP_REJECTS):
        self.root, self.max_side, self.quality = root, max_side, quality
        self.limiter = limiter
        self.rejects_left = keep_rejects
        self.bytes = 0
        self.lock = threading.Lock()

    def stored_ref(self, path: str, w, h, phash: str | None):
        """(size, phash) of the stored copy: from the file on disk, else from the manifest."""
        p = self.root / path
        try:
            with Image.open(p) as s:
                s = s.convert("RGB")
                return s.size, imagehash.phash(s), "file"
        except (OSError, ValueError):
            if phash and w and h:
                return (int(w), int(h)), imagehash.hex_to_hash(phash), "manifest"
            raise FileNotFoundError(f"stored copy missing: {path}")

    def __call__(self, sess: requests.Session, item) -> dict:
        out = {"uuid": item.uuid, "split": item.split, "status": "failed", "t": None}
        try:
            kind, data = get_largest(sess, item.url, self.limiter)
            with self.lock:
                self.bytes += len(data)
            out.update(src_kind=kind, bytes_src=len(data))
            im = Image.open(io.BytesIO(data))
            out["src_w"], out["src_h"] = im.size
            if max(im.size) <= SMALL_SIDE:
                out.update(status="skipped_small", error=f"original long side {max(im.size)} <= {SMALL_SIDE}")
                return out
            size_st, ph_st, ref = self.stored_ref(item.path, item.w, item.h, item.phash)
            orient = exif_orientation(im)
            hr = resize_hr(im, self.max_side, transpose=True)
            chk, used = identity_check(hr, size_st, ph_st), "exif"
            if not chk["ok"] and orient != 1:                      # the stored copy may not have honoured EXIF
                raw = resize_hr(Image.open(io.BytesIO(data)), self.max_side, transpose=False)
                chk2 = identity_check(raw, size_st, ph_st)
                if chk2["ok"]:
                    hr, chk, used = raw, chk2, "raw"
            out.update(w_hr=hr.size[0], h_hr=hr.size[1], phash_dist=chk["phash_dist"],
                       aspect_diff=chk["aspect_diff"], phash_hr=chk["phash_hr"], orient=f"{used}:{orient}")
            if not chk["ok"]:
                why = [] if chk["aspect_ok"] else [f"aspect {chk['aspect_diff']:.3f}"]
                why += [] if chk["phash_dist"] <= MAX_PHASH else [f"phash {chk['phash_dist']}"]
                out.update(status="rejected_mismatch", error=f"vs stored {size_st} ({ref}): " + ", ".join(why))
                self.keep_reject(item.uuid, hr, size_st)
                return out
            rel = hr_rel_path(item.path)
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            hr.save(tmp, "JPEG", quality=self.quality, optimize=True)
            tmp.replace(dst)
            out.update(status="ok", path_hr=rel, bytes_hr=dst.stat().st_size, error=None)
        except Exception as e:                                      # noqa: BLE001 - record and move on
            out.update(status="failed", error=f"{type(e).__name__}: {str(e)[:200]}")
        finally:
            out["t"] = time.time()
        return out

    def keep_reject(self, uuid: str, hr: Image.Image, size) -> None:
        with self.lock:
            if self.rejects_left <= 0:
                return
            self.rejects_left -= 1
        d = self.root / CACHE / "rejects"
        d.mkdir(parents=True, exist_ok=True)
        try:
            hr.resize(tuple(size), Image.Resampling.LANCZOS).save(d / f"{uuid}.jpg", "JPEG", quality=85)
        except OSError:
            pass


# ---------------------------------------------------------------- worker process

def mem_avail_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 1e9


def lane_plan(hosts: list[str], n_lanes: int, big: str) -> list[list[str]]:
    """Which host queues each lane serves, in order. Each small host gets one lane; every lane ends on `big`."""
    small = sorted(h for h in hosts if h != big)
    plan: list[list[str]] = [[] for _ in range(n_lanes)]
    for j, h in enumerate(small):
        plan[j % n_lanes].append(h)
    return [p + [big] for p in plan]


S3 = "inaturalist-open-data.s3.amazonaws.com"


class Control(threading.Thread):
    """Every 2 s: bandwidth (own cap / procs, and the project-wide share), memory pause, disk stop, checkpoint."""

    def __init__(self, root: Path, limiter: RateLimiter, writer: PartWriter, n_procs: int,
                 flush_every: float = 120.0):
        super().__init__(daemon=True)
        self.root, self.limiter, self.writer, self.n_procs = root, limiter, writer, n_procs
        self.share_lim = RateLimiter()
        self.share = BandwidthShare(root, self.share_lim)
        self.stop, self.halt, self.mem_ok = threading.Event(), threading.Event(), threading.Event()
        self.mem_ok.set()
        self.flush_every, self.last_flush = flush_every, time.monotonic()
        self.paused_s = 0.0
        self.tick()

    def own_cap(self) -> float:
        try:
            return float(json.loads((self.root / OWN_BW_FILE).read_text())["total_MBps"])
        except (OSError, ValueError, KeyError):
            return DEFAULT_MBPS

    def tick(self) -> None:
        self.share.update()
        own = self.own_cap() * 1e6 / self.n_procs if self.own_cap() > 0 else None
        rates = [r for r in (own, self.share_lim.rate) if r]
        self.limiter.rate = min(rates) if rates else None
        if mem_avail_gb() < MIN_AVAIL_GB:
            if self.mem_ok.is_set():
                print(f"[{time.strftime('%H:%M:%S')}] MemAvailable < {MIN_AVAIL_GB} GB: pausing fetches", flush=True)
            self.mem_ok.clear()
            self.paused_s += 2
        elif not self.mem_ok.is_set():
            print(f"[{time.strftime('%H:%M:%S')}] memory back: resuming", flush=True)
            self.mem_ok.set()
        if not self.stop.is_set() and shutil.disk_usage(self.root).free < MIN_FREE_GB * 2**30:
            print(f"free space below {MIN_FREE_GB} GB: draining and stopping", flush=True)
            self.stop.set()
        if time.monotonic() - self.last_flush > self.flush_every:
            self.writer.flush()
            self.last_flush = time.monotonic()

    def run(self) -> None:
        while not self.halt.wait(2):
            self.tick()

    def close(self) -> None:
        self.halt.set()
        self.share.close()


def run_worker(root: Path, todo: pd.DataFrame, n_lanes: int, n_procs: int, label: str) -> dict:
    tag = f"{int(time.time())}-{os.getpid()}"
    writer = PartWriter(root / CACHE, tag)
    limiter = RateLimiter()
    ctl = Control(root, limiter, writer, n_procs)
    q = load("data")["images"]
    fetch = HrFetcher(root, HR_MAX_SIDE, q["jpeg_quality"], limiter)
    queues: dict[str, deque] = defaultdict(deque)
    for it in todo.itertuples(index=False):
        queues[host_of(it.url)].append(it)
    plan = lane_plan(list(queues), n_lanes, S3)
    tries, oks = defaultdict(int), defaultdict(int)
    counts: dict[str, int] = defaultdict(int)
    lock = threading.Lock()

    def lane(hosts: list[str]) -> None:
        sess, cur = None, None
        for h in hosts:
            dq = queues.get(h)
            while dq and not ctl.stop.is_set():
                if not ctl.mem_ok.is_set():
                    time.sleep(2)
                    continue
                try:
                    it = dq.popleft()
                except IndexError:
                    break
                if tries[h] >= DEAD_HOST_AFTER and oks[h] == 0:
                    res = {"uuid": it.uuid, "split": it.split, "status": "failed",
                           "error": "HostDead: no successes this run", "t": time.time()}
                else:
                    if h != cur:                                    # one host per connection
                        if sess is not None:
                            sess.close()
                        sess, cur = new_session(), h
                    res = fetch(sess, it)
                    with lock:
                        tries[h] += 1
                        oks[h] += res["status"] != "failed"
                writer.add(res)
                with lock:
                    counts[res["status"]] += 1
        if sess is not None:
            sess.close()

    def on_term(signum, frame):                                     # finish the photos in hand, then flush
        print(f"[{label}] signal {signum}: draining", flush=True)
        ctl.stop.set()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    ctl.start()
    threads = [threading.Thread(target=lane, args=(p,), daemon=True, name=f"lane{i}") for i, p in enumerate(plan)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    total, last = len(todo), 0.0
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=1)
        now = time.monotonic()
        if now - last >= 60:
            last = now
            n = sum(counts.values())
            el = max(now - t0, 1e-6)
            rate = n / el
            eta = (total - n) / rate / 3600 if rate > 0 else float("nan")
            print(f"[{time.strftime('%H:%M:%S')}] {label} {n:,}/{total:,} {dict(counts)} {rate:.1f}/s "
                  f"{fetch.bytes / el / 1e6:.1f} MB/s cap {(limiter.rate or 0) / 1e6:.1f} "
                  f"mem {mem_avail_gb():.0f} GB ETA {eta:.1f} h", flush=True)
    writer.flush()
    ctl.close()
    n = sum(counts.values())
    print(f"[{time.strftime('%H:%M:%S')}] {label} done {n:,}/{total:,} {dict(counts)} "
          f"{fetch.bytes / 1e9:.2f} GB in {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    return dict(counts)


# ---------------------------------------------------------------- parent

def shard_assign(todo: pd.DataFrame, n_procs: int) -> pd.Series:
    """S3 photos by uuid hash; each small host goes whole to one process (so it uses one lane in total)."""
    hosts = todo.url.map(host_of)
    small = sorted(set(hosts) - {S3})
    owner = {h: i % n_procs for i, h in enumerate(small)}
    return pd.Series([owner[h] if h in owner else shard_of(u, n_procs) for u, h in zip(todo.uuid, hosts)],
                     index=todo.index)


def pending(root: Path, retry_failed: bool, only: set | None, limit: int) -> tuple[pd.DataFrame, list[dict]]:
    q = build_queue(root)
    if only is not None:
        q = q[q.uuid.isin(only)]
    done = done_uuids(root / CACHE, retry_failed=retry_failed)
    q = q[~q.uuid.isin(done)]
    small = q.orig_long <= SMALL_SIDE
    skips = skipped_rows(q[small])
    todo = q[~small]
    if limit:
        todo = todo.head(limit)
    return todo[TODO_COLS].reset_index(drop=True), skips


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=2, help="connections per process (total = procs x lanes)")
    ap.add_argument("--max-conns", type=int, default=8, help="refuse to start above this many connections")
    ap.add_argument("--passes", type=int, default=2, help="extra passes retry this run's failures")
    ap.add_argument("--retry-failed", action="store_true", help="also retry failures from earlier runs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-uuids", default=None, help="text file, one uuid per line")
    ap.add_argument("--max-mbps", type=float, default=None,
                    help=f"this job's total MB/s (persists in {OWN_BW_FILE}; 0 = no own cap)")
    ap.add_argument("--merge-every", type=float, default=20.0, help="minutes between manifest merges")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--shard", default=None, help="internal: i/N")
    args = ap.parse_args()

    root = data_root()
    cache = root / CACHE
    cache.mkdir(parents=True, exist_ok=True)
    if args.max_mbps is not None:
        (root / OWN_BW_FILE).write_text(json.dumps({"total_MBps": args.max_mbps}))
    if args.merge_only:
        df = write_manifest(root)
        print(f"{MANIFEST}: {len(df):,} rows {df.status.value_counts().to_dict()}")
        return
    if args.shard:                                                  # child
        i, n = map(int, args.shard.split("/"))
        todo = pd.read_parquet(cache / f"todo-{i}.parquet")
        print(f"shard {i}/{n}: {len(todo):,} to fetch, {args.lanes} lanes, nice {os.nice(0)}", flush=True)
        if len(todo):
            run_worker(root, todo, args.lanes, n, f"hr{i}/{n}")
        return

    if args.procs * args.lanes > args.max_conns:
        sys.exit(f"{args.procs} x {args.lanes} connections > --max-conns {args.max_conns}")
    only = set(Path(args.only_uuids).read_text().split()) if args.only_uuids else None
    logs = root / "ops/logs"
    logs.mkdir(parents=True, exist_ok=True)
    children: list[subprocess.Popen] = []
    stopping = threading.Event()

    def on_term(signum, frame):
        stopping.set()
        for p in children:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    stamp = time.strftime("%m%d-%H%M")
    for pas in range(max(args.passes, 1)):
        if stopping.is_set():
            break
        todo, skips = pending(root, args.retry_failed or pas > 0, only, args.limit)
        if skips:
            w = PartWriter(cache, f"{int(time.time())}-{os.getpid()}-skip")
            for r in skips:
                w.add(r)
            w.flush()
        print(f"[{time.strftime('%H:%M:%S')}] pass {pas}: {len(todo):,} to fetch, {len(skips):,} skipped_small "
              f"(manifest); splits {todo.split.value_counts().to_dict()}", flush=True)
        if todo.empty:
            break
        todo["shard"] = shard_assign(todo, args.procs)
        for i in range(args.procs):
            todo.loc[todo.shard == i, TODO_COLS].to_parquet(cache / f"todo-{i}.parquet", index=False)
        env = {**os.environ, "MALLOC_ARENA_MAX": "2"}
        base = [sys.executable, "-m", "transferner.data.download_hr", "--lanes", str(args.lanes)]
        children.clear()
        for i in range(args.procs):
            log = open(logs / f"download_hr-{stamp}-p{pas}-{i}of{args.procs}.log", "a")
            children.append(subprocess.Popen(base + ["--shard", f"{i}/{args.procs}"], stdout=log, stderr=log,
                                             env=env))
        print(f"started {args.procs} x {args.lanes} lanes: pids {[p.pid for p in children]}; "
              f"logs {logs}/download_hr-{stamp}-p{pas}-*", flush=True)
        last = time.monotonic()
        while any(p.poll() is None for p in children):
            time.sleep(5)
            if time.monotonic() - last > args.merge_every * 60:
                df = write_manifest(root)
                print(f"[{time.strftime('%H:%M:%S')}] merged {len(df):,} rows "
                      f"{df.status.value_counts().to_dict()}", flush=True)
                last = time.monotonic()
        print(f"pass {pas}: shards exited {[p.returncode for p in children]}", flush=True)
    df = write_manifest(root)
    print(f"[{time.strftime('%H:%M:%S')}] {MANIFEST}: {len(df):,} rows {df.status.value_counts().to_dict()}",
          flush=True)


if __name__ == "__main__":
    main()
