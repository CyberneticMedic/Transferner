"""scripts/bundle_server.py (D-051): byte ranges, 416, full GET and HEAD, HTTP/1.1 keep-alive with a Content-Length
on every response, uploads, and refusal of paths outside the bundle. Starts the real script on a free port of
127.0.0.1 with a temporary TRANSFERNER_DATA (never the live server on 8765). CPU only, no data needed:
  .venv/bin/python -m pytest -q tests/test_bundle_server.py"""
from __future__ import annotations

import http.client
import importlib.util
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bundle_server.py"
BODY = bytes((i * 7 + 3) % 256 for i in range(100_000))


def _load_module():
    spec = importlib.util.spec_from_file_location("bundle_server", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    data = tmp_path_factory.mktemp("transferner_data")
    bundle = data / "bundle"
    (bundle / "0.9").mkdir(parents=True)
    (bundle / "0.9" / "model.bin").write_bytes(BODY)
    (bundle / "empty.bin").write_bytes(b"")
    (bundle / "latest.json").write_text('{"version": "0.9", "manifest": "0.9/manifest.json"}')
    (data / "secret.txt").write_text("outside the bundle")
    port = _free_port()
    env = dict(os.environ, TRANSFERNER_DATA=str(data))
    proc = subprocess.Popen([sys.executable, str(SCRIPT), "--port", str(port), "--bind", "127.0.0.1"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError("bundle_server did not start")
        yield port, data
    finally:
        proc.terminate()                              # our own child, by its handle
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _get(conn: http.client.HTTPConnection, path: str, headers: dict | None = None, method: str = "GET"):
    conn.request(method, path, headers=headers or {})
    r = conn.getresponse()
    return r, r.read()


def test_byte_range_parsing():
    m = _load_module()
    assert m.byte_range(None, 100) is None
    assert m.byte_range("bytes=0-9", 100) == (0, 9)
    assert m.byte_range("bytes=90-", 100) == (90, 99)
    assert m.byte_range("bytes=90-500", 100) == (90, 99)          # last clamped to the end
    assert m.byte_range("bytes=-10", 100) == (90, 99)             # suffix
    assert m.byte_range("bytes=-500", 100) == (0, 99)
    assert m.byte_range("bytes=100-", 100) == m.UNSATISFIABLE
    assert m.byte_range("bytes=-0", 100) == m.UNSATISFIABLE
    assert m.byte_range("bytes=0-", 0) == m.UNSATISFIABLE
    assert m.byte_range("bytes=5-2", 100) is None                 # invalid: ignored
    assert m.byte_range("bytes=0-1,5-6", 100) is None             # several ranges: whole file
    assert m.byte_range("items=0-1", 100) is None
    assert m.byte_range("bytes=-", 100) is None


def test_full_get_and_head(server):
    port, _ = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    r, body = _get(c, "/0.9/model.bin")
    assert r.status == 200 and body == BODY
    assert r.version == 11
    assert r.getheader("Content-Length") == str(len(BODY))
    assert r.getheader("Accept-Ranges") == "bytes"
    r, body = _get(c, "/0.9/model.bin", method="HEAD")
    assert r.status == 200 and body == b""
    assert r.getheader("Content-Length") == str(len(BODY))
    r, body = _get(c, "/0.9/model.bin", {"Range": "bytes=10-19"}, method="HEAD")
    assert r.status == 206 and body == b"" and r.getheader("Content-Length") == "10"
    r, body = _get(c, "/latest.json")                              # the same connection after the HEADs
    assert r.status == 200 and b'"0.9"' in body
    c.close()


@pytest.mark.parametrize("header,first,last", [
    ("bytes=1000-1999", 1000, 1999),
    ("bytes=60000-", 60000, len(BODY) - 1),
    ("bytes=-500", len(BODY) - 500, len(BODY) - 1),
    ("bytes=99990-200000", 99990, len(BODY) - 1),
])
def test_ranges(server, header, first, last):
    port, _ = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    r, body = _get(c, "/0.9/model.bin", {"Range": header})
    assert r.status == 206
    assert r.getheader("Content-Range") == f"bytes {first}-{last}/{len(BODY)}"
    assert r.getheader("Content-Length") == str(last - first + 1)
    assert r.getheader("Accept-Ranges") == "bytes"
    assert body == BODY[first:last + 1]
    c.close()


def test_unsatisfiable_and_ignored_ranges(server):
    port, _ = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    r, body = _get(c, "/0.9/model.bin", {"Range": f"bytes={len(BODY)}-"})
    assert r.status == 416 and body == b""
    assert r.getheader("Content-Range") == f"bytes */{len(BODY)}"
    assert r.getheader("Content-Length") == "0"
    r, body = _get(c, "/empty.bin", {"Range": "bytes=0-"})
    assert r.status == 416
    r, body = _get(c, "/0.9/model.bin", {"Range": "bytes=0-1,5-6"})   # several ranges: the whole file
    assert r.status == 200 and body == BODY
    r, body = _get(c, "/0.9/model.bin", {"Range": "bytes=10-", "If-Range": "Mon, 01 Jan 2001 00:00:00 GMT"})
    assert r.status == 200 and body == BODY                          # If-Range for another version: the whole file
    c.close()


def test_keep_alive_reuses_one_connection(server):
    port, _ = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.connect()
    sock = c.sock
    for path, hdr in [("/latest.json", {}), ("/0.9/model.bin", {"Range": "bytes=5-9"}), ("/0.9/model.bin", {}),
                      ("/0.9/model.bin", {"Range": f"bytes={len(BODY)}-"}), ("/latest.json", {})]:
        r, _ = _get(c, path, hdr)
        assert r.status in (200, 206, 416)
        assert r.getheader("Content-Length") is not None
        assert not r.will_close, path
        assert c.sock is sock, f"{path}: a new connection"
    # an error response has a Content-Length too, and closes the connection (an unread request body cannot leak)
    r, body = _get(c, "/nope.bin")
    assert r.status == 404 and r.getheader("Content-Length") == str(len(body)) and r.will_close
    c.close()


def test_upload_and_its_rules(server):
    port, data = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/upload/moto-test/photo.jpg", body=b"jpegbytes")
    r = c.getresponse(); r.read()
    assert r.status == 201 and r.getheader("Content-Length") == "0" and not r.will_close
    c.request("POST", "/upload/moto-test/photo.jpg", body=b"second")    # never overwritten: a numbered name
    r = c.getresponse(); r.read()
    assert r.status == 201
    r, _ = _get(c, "/latest.json")                                     # keep-alive after an upload
    assert r.status == 200
    c.request("POST", "/upload/moto-test/observations.csv", body=b"a,b\n")
    c.getresponse().read()
    c.request("POST", "/upload/moto-test/observations.csv", body=b"a,b\n1,2\n")   # re-sent whole: replaced
    c.getresponse().read()
    logs = data / "field_logs" / "moto-test"
    assert (logs / "photo.jpg").read_bytes() == b"jpegbytes"
    assert (logs / "photo.1.jpg").read_bytes() == b"second"
    assert (logs / "observations.csv").read_bytes() == b"a,b\n1,2\n"
    assert not list(logs.glob("*.part"))
    c.close()
    for path, body, code in [("/upload/../x.txt", b"x", 400), ("/upload/a/b/c.txt", b"x", 400),
                             ("/upload/dev/.hidden", b"x", 400), ("/upload/dev/empty.txt", b"", 413)]:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("POST", path, body=body)
        r = c.getresponse()
        body_back = r.read()
        assert r.status == code, path
        assert r.getheader("Content-Length") == str(len(body_back))
        c.close()
    assert not (data / "field_logs" / "x.txt").exists() and not (data / "x.txt").exists()


def test_paths_outside_the_bundle_are_refused(server):
    port, data = server
    for path in ["/../secret.txt", "/%2e%2e/secret.txt", "/0.9/../../secret.txt", "/..%2fsecret.txt"]:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        r, body = _get(c, path, {"Range": "bytes=0-"})
        assert b"outside the bundle" not in body, path
        assert r.status == 404, (path, r.status)
        c.close()
