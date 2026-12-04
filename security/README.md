# Security

Security workstream for Transferner. Everything in this folder is additive: no file outside
`security/` is modified by anything here, and none of the tools write to the repo or to
`$TRANSFERNER_DATA`.

Owner: security side of the project. Scope: the app, the bundle/update channel, the home bundle
server, the training-data supply chain, and the unattended agent loop.

| File | What it is |
|---|---|
| `THREAT-MODEL.md` | Assets, trust boundaries, adversaries, attack paths. Read this first. |
| `FINDINGS.md` | Ranked findings with file:line evidence, impact, and the fix for each. |
| `REMEDIATION.md` | The work, ordered, with concrete diffs sketched. Nothing applied. |
| `design/bundle-signing.md` | Design for signing `latest.json` + the manifest, and rollback protection. |
| `tools/scan_repo.sh` | Read-only repo scan: secrets across all revisions, cleartext, gitignore gaps. |
| `tools/manifest_abuse_test.py` | Local-only harness that reproduces the path-traversal and downgrade findings against a sandbox directory. 127.0.0.1 only. |

## Status as of 2026-11-30

Reviewed against app 0.7.3 (versionCode 14) and bundle 0.9, `main` at the commit in the working
tree. Read in full: `BundleRepository.kt`, `AppUpdater.kt`, `HttpFetch.kt`, `Servers.kt`,
`Downloads.kt`, `DownloadService.kt`, `ObservationLog.kt`, `WalkRecorder.kt`, `Prefs.kt`,
`BundleModels.kt`, `AndroidManifest.xml`, `network_security_config.xml`, `build.gradle.kts`,
`scripts/bundle_server.py`, `scripts/publish_apk.py`, `scripts/serve_bundle.sh`,
`scripts/overnight.sh`, `scripts/q.sh`, `scripts/fetch_negatives.sh`, `ops/prompt.md`,
`ops/OVERNIGHT.md`, `docs/`, `configs/`, and the trust-relevant parts of `DECISIONS.md`
(D-034, D-036, D-042, D-045, D-047, D-051).

Pattern-scanned only: the ML training and eval modules, `core/Traits.kt`, the Compose UI screens,
`tests/`, and `proposal/`.

Not reviewed (out of reach from this checkout): `~/.claude/CLAUDE.md` and the agent's actual
permission configuration, the training box's host posture, the `local.properties` contents, and
the deploy key's scope.

Verified by running, not only by reading:

- **S-04** reproduced end to end on an API 36 AOSP emulator with app 0.7.3 — see
  "Verified on device" in `FINDINGS.md#s-04`. Depths corrected from that run.
- **S-02** not yet exercised: the test install had no prior bundle, so `0.3` was a first install
  rather than a downgrade. Needs a higher version installed first.
- Every other finding is still read-from-code only.

## Ground rules this workstream follows

1. No change to a shipped warning path without the monotone gate (D-051 (e)) re-run against the
   published catalog. A security fix must not silently weaken a toxicity warning.
2. No security control is "done" until it fails closed. A signature check that falls back to
   unsigned on parse error is not a signature check.
3. Fixes land behind the same evidence bar as the rest of the project: a test that fails before
   and passes after, named in `REMEDIATION.md`.
