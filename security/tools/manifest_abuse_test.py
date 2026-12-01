#!/usr/bin/env python3
"""Local-only harness for S-04 (manifest path traversal) and S-02 (bundle downgrade).

Two independent things, both offline and both safe to run:

  check   Reference implementation of the path validator proposed in FINDINGS.md#s-04, run over a
          table of hostile and legitimate manifest paths. Pure logic, no network, no filesystem.
          Use it to agree on the rule before writing the Kotlin, then mirror the same table in a
          Kotlin ManifestPathTest.

  serve   Serves a sandbox bundle on 127.0.0.1 whose manifest contains traversal paths and a lower
          version than the real one, so the app's own opt-in Gradle test can be pointed at it and
          the behaviour observed. Binds loopback only, refuses any other bind, and writes solely
          into a temporary directory it creates.

Usage:
    python3 security/tools/manifest_abuse_test.py check
    python3 security/tools/manifest_abuse_test.py serve [--port 8799]

Then point the app at it. On the host JVM tests:
    cd ~/Transferner/app
    ./gradlew testDebugUnitTest -Ptransferner.server=http://127.0.0.1:8799/
On an Android emulator, host loopback is 10.0.2.2 from inside the AVD:
    enter http://10.0.2.2:8799/ in the app's Setup screen
    (or `adb reverse tcp:8799 tcp:8799` and enter http://127.0.0.1:8799/)

Before the S-04 fix, the download writes outside the bundle directory (the harness prints where).
After the fix, it must refuse the manifest and write nothing.

This exercises your own application against your own loopback server. It contains no exploit
against anything else and makes no outbound connection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path

# --------------------------------------------------------------------------- the proposed rule

SAFE_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")


def safe_path(p: str) -> bool:
    """Mirror of the Kotlin validator proposed in FINDINGS.md#s-04.

    A manifest path is accepted only when it is a relative, forward-slash path whose every segment
    is a plain name. Rejecting the whole manifest on any violation is deliberate: a manifest with
    one hostile entry is not a manifest to take the rest of seriously.
    """
    if not p or p.startswith("/") or "\\" in p or "\x00" in p:
        return False
    parts = p.split("/")
    return all(seg not in ("", ".", "..") and SAFE_SEGMENT.fullmatch(seg) for seg in parts)


def safe_version(v: str) -> bool:
    """`version` becomes a directory name directly (BundleRepository.kt:157), so one segment only."""
    return bool(v) and SAFE_SEGMENT.fullmatch(v) is not None


# Depth map. `path` is joined to dir = <filesDir>/bundle/<version>, so:
#     ../x          -> <filesDir>/bundle/x          out of the version dir
#     ../../x       -> <filesDir>/x                 out of the bundle root
#     ../../../x    -> /data/data/<pkg>/x           the app data root, where shared_prefs lives
#     ../../../../x -> /data/data/x                 outside the app sandbox; the OS refuses it
# Three levels is what reaches the real shared_prefs. Verify on a device, not from this comment.
CASES: list[tuple[str, bool, str]] = [
    # path,                                         accepted?, why it is in the table
    ("manifest.json",                               True,  "ordinary top-level file"),
    ("catalog.json",                                True,  "the warning data"),
    ("thumbs/0421.jpg",                             True,  "one subdirectory, 4190 of these per bundle"),
    ("species_cpu-small.tflite",                    True,  "hyphen and underscore in a real filename"),
    ("detector_rg.json",                            True,  "the app:11 regions sidecar"),
    ("../../../shared_prefs/transferner.xml",       False, "S-04 primary: the REAL prefs; pins `server` permanently"),
    ("../../shared_prefs/transferner.xml",          False, "two levels: lands in filesDir/shared_prefs/, which nothing reads"),
    ("../databases/x.db",                           False, "escapes the version dir into filesDir/bundle/"),
    ("thumbs/../../../files/log/observations.csv",  False, "traversal hidden mid-path"),
    ("/etc/passwd",                                 False, "absolute path"),
    ("..",                                          False, "bare parent"),
    (".",                                           False, "bare current"),
    ("", False,                                            "empty"),
    ("a//b.json",                                   False, "empty segment"),
    ("..\\..\\windows.ini",                         False, "backslash separator"),
    ("thumbs/.hidden",                              False, "segment must start alphanumeric"),
    ("ok/\x00evil",                                 False, "NUL injection"),
    ("-leading-dash.json",                          False, "segment must start alphanumeric"),
]

VERSION_CASES: list[tuple[str, bool, str]] = [
    ("0.9",      True,  "the current bundle version"),
    ("1.0",      True,  "the next one"),
    ("..",       False, "dir becomes filesDir: arbitrary write, plus arbitrary delete at line 231"),
    ("../..",    False, "same, one level further up"),
    ("a/b",      False, "version is one directory segment, not a path"),
    ("",         False, "empty"),
]


def cmd_check() -> int:
    bad = 0
    print("manifest path validator — FINDINGS.md#s-04\n")
    print(f"  {'verdict':8} {'expected':8} path")
    print("  " + "-" * 74)
    for p, expected, why in CASES:
        got = safe_path(p)
        ok = got == expected
        bad += not ok
        shown = repr(p) if (not p or "\x00" in p) else p
        mark = "accept" if got else "REJECT"
        print(f"  {mark:8} {'accept' if expected else 'REJECT':8} {shown:<46} {'' if ok else '<< MISMATCH '}{why}")

    print("\nmanifest.version (becomes a directory name directly)\n")
    for v, expected, why in VERSION_CASES:
        got = safe_version(v)
        ok = got == expected
        bad += not ok
        mark = "accept" if got else "REJECT"
        print(f"  {mark:8} {'accept' if expected else 'REJECT':8} {v!r:<46} {'' if ok else '<< MISMATCH '}{why}")

    print()
    if bad:
        print(f"{bad} case(s) disagree with the rule — fix safe_path/safe_version before porting to Kotlin")
        return 1
    print(f"all {len(CASES) + len(VERSION_CASES)} cases behave as specified.")
    print("Port this table to app/app/src/test/.../ManifestPathTest.kt alongside the Kotlin validator.")
    return 0


# --------------------------------------------------------------------------- the sandbox server

# A valid SpeciesModels document. downloadLocked() parses species.json BEFORE it fetches any
# file, so a placeholder here aborts the download and no traversal is ever attempted. RAM on the
# AVD is ~4 GB, so DevicePlanner.plan() falls past "gpu" (needs >=10) and "cpu" (needs >=6) and
# selects "cpu-small".
SPECIES = {"variants": [
    {"id": i, "label": l, "model": f"species_{i}.tflite", "variant": i, "accelerator": a,
     "min_ram_gb": r, "bytes": 1, "signature": "serving_default",
     "input": {"name": "input", "dtype": "float32", "shape": [1, 3, 224, 224]},
     "output": {"name": "output", "dtype": "float32", "shape": [1, 1024]},
     "preprocess": {"mean": [0.481, 0.457, 0.408], "std": [0.268, 0.261, 0.275]}}
    for i, l, a, r in (("gpu", "W8A16 (GPU)", "GPU", 10.0),
                       ("cpu", "dynamic INT8 (CPU)", "CPU", 6.0),
                       ("cpu-small", "INT4 (CPU, small)", "CPU", 0.0))
]}


def build_sandbox(root: Path, version: str) -> Path:
    """A minimal bundle whose manifest carries three traversal entries and a low version."""
    vdir = root / version
    vdir.mkdir(parents=True)
    files: list[dict] = []

    def record(declared_path: str, payload: bytes) -> None:
        files.append({"path": declared_path, "bytes": len(payload),
                      "sha256": hashlib.sha256(payload).hexdigest()})

    def add_plain(name: str, payload: bytes) -> None:
        (vdir / name).write_bytes(payload)
        record(name, payload)

    def add_escape(declared_path: str, payload: bytes) -> None:
        """The app requests vbase + declared_path. Whether the HTTP client collapses the '..'
        segments before sending decides where the server looks, so write the payload at both
        candidate locations and let the fetch succeed either way. Only the DECLARED path escapes
        -- that is the finding: the app trusts `path` to choose its write location."""
        record(declared_path, payload)
        tail = "/".join(seg for seg in declared_path.split("/") if seg != "..")
        for base in (root, vdir):
            dst = base / tail
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(payload)

    proof = b'{"note": "S-04 proof: written outside the bundle directory"}\n'

    # species.json must deserialize; the rest are parsed only by load(), after the download.
    add_plain("species.json", json.dumps(SPECIES).encode())
    for name in ("catalog.json", "head.json", "detector.json"):
        add_plain(name, proof)

    add_escape("../../../shared_prefs/S04_PROOF.xml", proof)   # the real prefs
    add_escape("../../S04_PROOF_files_dir.json", proof)        # filesDir/
    add_escape("../S04_PROOF_bundle_root.json", proof)         # filesDir/bundle/

    manifest = {"version": version, "created": "2026-11-30T00:00:00+0000", "min_app": 0, "files": files}
    (vdir / "manifest.json").write_text(json.dumps(manifest, indent=0))
    (root / "latest.json").write_text(json.dumps({
        "version": version,
        "manifest": f"{version}/manifest.json",
        "min_app": 0,
    }))
    return vdir


def cmd_serve(port: int, version: str) -> int:
    root = Path(tempfile.mkdtemp(prefix="transferner-s04-"))
    try:
        build_sandbox(root, version)
        handler = partial(SimpleHTTPRequestHandler, directory=str(root))
        httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)   # loopback only, never 0.0.0.0
        print(f"sandbox bundle: {root}")
        print(f"serving on     http://127.0.0.1:{port}/   (loopback only; ^C to stop)\n")
        print("manifest declares three escaping paths, at increasing depth from")
        print("  <filesDir>/bundle/<version>:")
        print("    ../S04_PROOF_bundle_root.json        -> <filesDir>/bundle/")
        print("    ../../S04_PROOF_files_dir.json       -> <filesDir>/")
        print("    ../../../shared_prefs/S04_PROOF.xml  -> /data/data/<pkg>/shared_prefs/   <-- the real prefs\n")
        print(f"latest.json announces version {version!r} — lower than the published 0.9, which")
        print("exercises S-02 as well: AppViewModel.kt:271 offers it because it compares `!=`.\n")
        print("JVM unit tests (host):")
        print("    cd ~/Transferner/app")
        print(f"    ./gradlew testDebugUnitTest -Ptransferner.server=http://127.0.0.1:{port}/")
        print("Android emulator: host loopback is 10.0.2.2 from inside the AVD, so enter")
        print(f"    http://10.0.2.2:{port}/")
        print(f"in the app's Setup screen (or `adb reverse tcp:{port} tcp:{port}` and use 127.0.0.1).\n")
        print("Then look for S04_PROOF* outside <filesDir>/bundle/:")
        print("    adb shell run-as io.github.cyberneticmedic.transferner ls -R files/ ..")
        print("Expect 'the bundle did not load' afterwards: the payloads are placeholders, and the")
        print("traversal already happened during fetch, before load() parses anything.")
        print("After the fix: the manifest must be refused and nothing written at all.\n")
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        shutil.rmtree(root, ignore_errors=True)
        print(f"removed {root}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="run the path-validator table (offline, no filesystem)")
    s = sub.add_parser("serve", help="serve a hostile sandbox bundle on 127.0.0.1")
    s.add_argument("--port", type=int, default=8799)
    s.add_argument("--version", default="0.3", help="announced bundle version (low, to exercise S-02)")
    a = ap.parse_args()
    return cmd_check() if a.cmd == "check" else cmd_serve(a.port, a.version)


if __name__ == "__main__":
    sys.exit(main())
