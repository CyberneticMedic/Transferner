"""Home-network server for the app prototype (D-034/D-036): serves $TRANSFERNER_DATA/bundle/ (APK, index page,
model bundle) and accepts the app's observation-log uploads.

  GET  /...                               static files from the bundle directory (HEAD too)
  POST /upload/<device>/<file>            body = file bytes; saved to $TRANSFERNER_DATA/field_logs/<device>/<file>

Names are restricted to [A-Za-z0-9._-] (no paths), files to 25 MB, and an existing file is never overwritten
(a new name gets a numeric suffix), except observations.csv, which the app re-sends whole. Plain HTTP on the
home network only, like the bundle itself. Run through scripts/serve_bundle.sh.

D-051: HTTP/1.1 keep-alive (one connection serves many of the bundle's ~4,200 files; every response carries a
Content-Length, errors close the connection), TCP_NODELAY (without it each keep-alive response waits ~40 ms for a
delayed ACK), and single byte ranges (`bytes=a-b`, `bytes=a-`, `bytes=-n`: 206 with Content-Range, 416 when
unsatisfiable, the whole file for any other form), so the app resumes a partly fetched file. Apps before 0.7.3 send
no Range header and see the same 200 responses as before."""
from __future__ import annotations

import argparse
import os
import re
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
MAX_BYTES = 25 * 1024 * 1024
RANGE = re.compile(r"bytes=(\d*)-(\d*)")
UNSATISFIABLE = "unsatisfiable"


def byte_range(header: str | None, size: int) -> tuple[int, int] | str | None:
    """One RFC 9110 byte range against a file of `size` bytes: (first, last) inclusive, UNSATISFIABLE (416), or None
    to ignore the header and send the whole file (absent, malformed, another unit, or several ranges)."""
    if not header:
        return None
    m = RANGE.fullmatch(header.strip())
    if m is None:
        return None
    first, last = m.groups()
    if first == "" and last == "":
        return None
    if first == "":                                   # suffix range: the last n bytes
        n = int(last)
        if n == 0 or size == 0:
            return UNSATISFIABLE
        return max(0, size - n), size - 1
    a = int(first)
    if last and int(last) < a:                        # invalid range: ignored, per RFC 9110 14.1.1
        return None
    if a >= size:
        return UNSATISFIABLE
    return a, min(int(last), size - 1) if last else size - 1


class _Limited:
    """The first `n` bytes of an open file, for do_GET's copyfile."""

    def __init__(self, f, n: int):
        self.f, self.left = f, n

    def read(self, size: int = -1) -> bytes:
        if self.left <= 0:
            return b""
        b = self.f.read(self.left if size < 0 else min(size, self.left))
        self.left -= len(b)
        return b

    def close(self) -> None:
        self.f.close()


class Handler(SimpleHTTPRequestHandler):
    uploads: Path = Path(".")
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True     # headers and body go out in separate writes; measured 7.14 s -> 0.03 s for 200 thumbnails
    timeout = 300                      # an idle keep-alive connection (or a stalled transfer) is closed after 5 min

    def send_response(self, code, message=None):
        self._status = code
        super().send_response(code, message)

    def end_headers(self):
        if getattr(self, "_ranged", False) and getattr(self, "_status", 0) in (HTTPStatus.OK, HTTPStatus.PARTIAL_CONTENT):
            self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def log_error(self, format, *args):  # noqa: A002 (http.server naming)
        if args and isinstance(args[0], TimeoutError):  # an idle keep-alive connection timing out is not an error
            return
        super().log_error(format, *args)

    def send_head(self):
        """GET/HEAD. A file gets Accept-Ranges, and a satisfiable single Range gets 206 with only those bytes.
        Directories, missing files and requests without Range go through SimpleHTTPRequestHandler unchanged."""
        self._ranged = False
        path = self.translate_path(self.path)
        if os.path.isdir(path) or path.endswith("/") or not os.path.isfile(path):
            return super().send_head()
        self._ranged = True
        header = self.headers.get("Range")
        if header is None or ("If-Range" in self.headers and not self._if_range_matches(path)):
            return super().send_head()
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None
        try:
            fs = os.fstat(f.fileno())
            r = byte_range(header, fs.st_size)
            if r is None:
                f.close()
                return super().send_head()
            if r == UNSATISFIABLE:
                f.close()
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{fs.st_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            first, last = r
            f.seek(first)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Content-Range", f"bytes {first}-{last}/{fs.st_size}")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            return _Limited(f, last - first + 1)      # do_GET copies it and closes it; do_HEAD only closes it
        except BaseException:
            f.close()
            raise

    def _if_range_matches(self, path: str) -> bool:
        """If-Range with our Last-Modified date (we send no ETag): the range applies only to that version."""
        return self.headers.get("If-Range", "").strip() == self.date_time_string(os.stat(path).st_mtime)

    def do_POST(self):  # noqa: N802 (http.server naming)
        parts = self.path.strip("/").split("/")
        if len(parts) != 3 or parts[0] != "upload" or not all(NAME.match(p) for p in parts[1:]) or ".." in self.path:
            self.send_error(400, "expected /upload/<device>/<file>")
            return
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0 or n > MAX_BYTES:
            self.send_error(413, "empty or too large")
            return
        d = self.uploads / parts[1]
        d.mkdir(parents=True, exist_ok=True)
        dst = d / parts[2]
        if dst.exists() and parts[2] != "observations.csv":
            stem, suf, k = dst.stem, dst.suffix, 1
            while dst.exists():
                dst = d / f"{stem}.{k}{suf}"
                k += 1
        data = self.rfile.read(n)
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        self.send_response(201)
        self.send_header("Content-Length", "0")
        self.end_headers()
        self.log_message("upload %s (%d bytes)", dst.relative_to(self.uploads), n)


def make_server(root: Path, bind: str, port: int) -> ThreadingHTTPServer:
    Handler.uploads = root / "field_logs"
    Handler.uploads.mkdir(exist_ok=True)
    return ThreadingHTTPServer((bind, port), partial(Handler, directory=str(root / "bundle")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="0.0.0.0")
    args = ap.parse_args()
    make_server(Path(os.environ["TRANSFERNER_DATA"]), args.bind, args.port).serve_forever()


if __name__ == "__main__":
    main()
