# Remediation plan

Ordered by (consequence × ease), not by severity alone. Nothing here is applied — every item is a
proposal with the concrete change sketched so the dev side can accept or reject it on sight.

Two constraints shape the ordering:

- **The key rotation gets cheaper the earlier it happens.** At two phones it costs one uninstall.
  After the app has users it is close to impossible. Do it first even though S-01 is the worse
  finding.
- **Nothing may weaken a warning.** Any change touching the catalog, tuning, or warning path must
  re-run `python -m transferner.export.bundle --monotone-check` against the published catalog
  before publishing (D-051 (e)).

---

## Phase 0 — This week (hours, no app changes)

### 0.1 Rotate the signing key — S-03

```bash
keytool -genkeypair -v \
  -keystore ~/secure/transferner-release.keystore \
  -alias transferner -keyalg RSA -keysize 4096 -validity 10000
# passphrase -> password manager, never into git
```

`build.gradle.kts`:

```kotlin
val keyProps = Properties().apply {
    rootProject.file("local.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}
signingConfigs {
    create("sideload") {
        storeFile = file(System.getenv("TRANSFERNER_KEYSTORE")
            ?: keyProps.getProperty("transferner.keystore"))
        storePassword = System.getenv("TRANSFERNER_KEYSTORE_PW")
            ?: keyProps.getProperty("transferner.keystore.pw")
        keyAlias = "transferner"
        keyPassword = storePassword
    }
}
```

Update `SIDELOAD_CERT_SHA256` in `scripts/publish_apk.py:19`. Keep the keystore **off** the training
box. Uninstall + reinstall on both phones (this wipes app data: bundle re-downloads, log is lost —
Send the log first).

Consider `apksigner --lineage` at the same time so the *next* rotation needs no uninstall.
Treat the old key as compromised, not retired.

### 0.2 Lock down the bundle server — S-05

Bind to the tailnet address, add a bearer token, run as a dedicated user.

```python
# bundle_server.py
TOKEN = os.environ["TRANSFERNER_UPLOAD_TOKEN"]

def do_POST(self):
    got = self.headers.get("Authorization", "")
    if not hmac.compare_digest(got, "Bearer " + TOKEN):
        self.send_error(401, "unauthorized"); return
    ...
```

App side: read it from `BuildConfig` (sourced from `local.properties`, already gitignored) and set
the header in `ObservationLog.post` (`:119-130`).

Then:

- `--bind` defaults to the tailnet IP, not `0.0.0.0`.
- Drop the `observations.csv` overwrite exemption; write `observations.<stamp>.csv` and merge
  offline.
- Stream the body in 64 KiB chunks to `.part` instead of `rfile.read(n)`.
- systemd unit as `transferner-srv`, `ProtectSystem=strict`,
  `ReadWritePaths=$TRANSFERNER_DATA/field_logs`, `ReadOnlyPaths=$TRANSFERNER_DATA/bundle`,
  `NoNewPrivileges=yes`, `PrivateTmp=yes`, `MemoryMax=2G`.

The systemd confinement is the part that matters: it is what stops a bug here from reaching the
signing key.

### 0.3 Repo hygiene — S-11

Add `.gitattributes` and the secret patterns to `.gitignore` (both listed in `FINDINGS.md`). Move
the Windows clone out of OneDrive to `C:\dev\Transferner`.

### 0.4 Verify the agent loop's real permissions — S-07

Before deciding anything: dump the effective permission set from `~/.claude/`, and check the deploy
key's scope on GitHub (read/write? which branches? is `main` protected?). The S-07 severity is
provisional until this is known.

---

## Phase 1 — Next (the actual fix: signed, rollback-proof updates)

### 1.1 Sign the manifest — S-01

Full design in `design/bundle-signing.md`. Summary:

- Ed25519 keypair, private half offline (same removable media as the release keystore).
- `bundle.py` writes `latest.json` + `latest.json.sig` and `manifest.json` + `manifest.json.sig`.
- Public key embedded as a `buildConfigField` in the APK.
- `BundleRepository.text()` becomes `verifiedText()`; no file is fetched before the manifest's
  signature verifies. Fail closed — no "unsigned fallback" path, ever.
- Same for `app.json` in `AppUpdater.check` (`:31-38`).

Ships as app 0.8 + bundle 1.0. Phones on 0.7.3 need one manual update first; bundle 1.0 sets
`min_app` accordingly so the old app refuses it.

### 1.2 Reject downgrades — S-02

```kotlin
// BundleModels.kt
@Serializable
data class Latest(
    val version: String,
    val manifest: String,
    @SerialName("min_app") val minApp: Long = 0,
    val serial: Long = 0,                 // monotonic, inside the SIGNED payload
)

fun Latest.newerThan(installedSerial: Long) = serial > installedSerial
```

`AppViewModel.kt:271` becomes a `serial >` comparison against the highest serial ever installed,
stored in `Prefs`. A rollback stays possible, but only from Settings with an explicit confirmation.

### 1.3 Validate manifest paths — S-04

The `safePath()` validator and the `canonicalPath.startsWith` containment check from
`FINDINGS.md#s-04`, applied at every write site in `BundleRepository`. Regression test:
`tools/manifest_abuse_test.py` currently passes (meaning the attack works); after the fix it must
fail to escape.

### 1.4 Scope cleartext, drop the hardcoded default — S-06

`domain-config` for the real server only, or `tailscale cert` + `cleartextTrafficPermitted="false"`.
Remove `Prefs.DEFAULT_SERVER`; Setup requires an explicit address. `Servers.label` reports which
candidate *verified*, not which string pattern matched.

### 1.5 Phone-side monotone check — S-02, the half that catches honest mistakes

At install, store a digest of the catalog's warning levels (per species banner rank, per genus live
level, buzzing set). On the next install, compare; if any level falls, refuse and surface it. This
is D-051 (e) enforced where it can't be bypassed, and it also catches a *forward* bundle that
weakens a warning by accident — which the build-side gate can only catch if it is run.

---

## Phase 2 — Supply chain and data (background work)

| Item | Finding | Change |
|---|---|---|
| 2.1 | S-08 | `uv lock` committed; `uv sync --frozen` in README setup |
| 2.2 | S-08 | Pin every HF model by commit SHA; pass `revision=` at all 4 call sites |
| 2.3 | S-08 | `checksums.txt` beside `fetch_negatives.sh`; verify after download; COCO over HTTPS |
| 2.4 | S-10 | `safe_get()` in `utils/http.py` (scheme allowlist, private-IP rejection, redirect re-check); use from `download.py`, `openimages_plants.py`, `negatives.py` |
| 2.5 | S-08 | Explicit `weights_only=True` at every `torch.load` |
| 2.6 | S-09 | `record_walks` default false + first-run consent; retention cap; EXIF strip before upload |
| 2.7 | S-07 | Agent loop under a dedicated user, egress allowlist, no key access, `gitleaks` pre-push |

---

## Test plan

Each fix needs a test that fails before and passes after. Where one exists, it is named.

| Fix | Test |
|---|---|
| 1.1 signing | New `SignedManifestTest`: valid sig installs; flipped byte, wrong key, missing `.sig`, and truncated sig all refuse. Fail-closed asserted explicitly |
| 1.2 downgrade | Extend `UpgradeTest` (already takes `-Ptransferner.mirrorFrom/mirrorTo`) with a reverse pair: 0.9 → 0.8 must refuse |
| 1.3 traversal | `tools/manifest_abuse_test.py` — must stop escaping. Add a Kotlin `ManifestPathTest` for the validator |
| 1.5 monotone | Reuse `tests/fixtures/warning_parity.json`; a catalog with a lowered level must refuse at install |
| 0.2 server auth | Extend `tests/test_bundle_server.py`: POST without the header → 401 before the body is read |
| 2.4 SSRF | Unit test: `http://192.168.1.69:8765/x`, `http://127.0.0.1/`, `file:///etc/passwd`, and a redirect to a private IP all rejected |

Full Kotlin suite (110 tests) and pytest (60) must stay green. Re-run the monotone gate against the
published catalog before any bundle that touches the warning path.

---

## Explicitly not recommended

- **Rewriting git history to purge the `android` password.** It is a known-weak password for a key
  being rotated anyway; rewriting a public repo's history breaks every clone and doesn't recall
  what's already out there. Rotate and move on.
- **Certificate pinning on top of Ed25519 manifest signing.** Redundant for this threat model and
  it makes `tailscale cert` renewals painful.
- **Making the repo private.** The openness is a deliberate project choice and the research is
  better for it. Fix the things that shouldn't have been public (the key) rather than the policy.
- **Dropping the tailnet names from the APK.** They aren't a meaningful secret — the tailnet
  requires a key to join. Just stop treating them as one in the comments.
