# Findings

App 0.7.3 (versionCode 14) / bundle 0.9, reviewed 2026-11-30. Severity is by consequence in *this*
deployment (two phones, one LAN, one tailnet), with a note where it changes if the app ships.

Line numbers are from the working tree at review time.

| ID | Finding | Severity | Asset |
|---|---|---|---|
| [S-01](#s-01) | Update channel is unauthenticated; the manifest hash chain proves nothing about origin | **Critical** | A1 |
| [S-02](#s-02) | Bundle downgrade accepted; the monotone warning gate is server-side only | **Critical** | A1 |
| [S-03](#s-03) | APK signing key is the debug keystore, password committed in a public repo | **High** | A2 |
| [S-04](#s-04) | Path traversal via manifest `path` / `version` into app-private storage | **High** | A1, phone |
| [S-05](#s-05) | Upload endpoint unauthenticated and unbounded, on the box holding both keys | **High** | A3, A4, A5 |
| [S-06](#s-06) | Cleartext permitted app-wide, plus a hardcoded RFC1918 default server | **Medium** | A1 |
| [S-07](#s-07) | Unattended agent with auto-approved permissions pushes to a public repo | **Medium** | A3, A6 |
| [S-08](#s-08) | Build supply chain: no lockfile, unpinned model revisions, unverified bulk downloads | **Medium** | A5, A6 |
| [S-09](#s-09) | Walk recording on by default; photos uploaded unauthenticated | **Medium** | A4 |
| [S-10](#s-10) | SSRF and decompression-bomb surface in the image downloader | **Low** | A3 |
| [S-11](#s-11) | Repo hygiene: no `.gitattributes`, clone inside OneDrive, tailnet names in the APK | **Low** | A6 |

No private keys, tokens, or credentials other than S-03 were found across all revisions on `main`
and `setup/data-pipeline`. See `tools/scan_repo.sh` for the scan that establishes this.

---

## S-01 — Update channel is unauthenticated {#s-01}

**Severity: Critical.** Attack path P1.

### Evidence

`BundleRepository.kt:84-96, 148-154` — the whole chain is plain HTTP from one host:

```kotlin
private fun text(url: String): String {
    val c = HttpFetch.open(url)            // HttpURLConnection, http://
    ...
}
fun remoteLatest(server: String): Latest =
    BundleJson.decodeFromString<Latest>(text(base + "latest.json"))
...
val latest = BundleJson.decodeFromString<Latest>(text(base + "latest.json"))
val manifestText = text(base + latest.manifest)
val manifest = BundleJson.decodeFromString<Manifest>(manifestText)
```

`HttpFetch.open` (`HttpFetch.kt:80-87`) sets timeouts and `Accept-Encoding`, and nothing else. No
TLS, no pinning, no signature verification anywhere in the module.

`Servers.kt:21-22` — the candidate list and the order that makes a squatter viable:

```kotlin
fun candidates(saved: String, extra: List<String> = tailnet): List<String> =
    (listOf(saved, Prefs.DEFAULT_SERVER) + extra).map(::norm).filter { it.isNotEmpty() }.distinct()
```

`Prefs.kt:110` — `const val DEFAULT_SERVER = "http://192.168.1.69:8765/"`, in a public repo.

### Impact

The SHA-256 manifest is an integrity check against corruption, not an authenticity check. Whoever
answers the probe authors both the files and the hashes. An attacker in position T1/T2/T4 serves a
bundle whose `catalog.json` omits toxic rows, whose `tuning.json` disables the presence gate, or
whose `forage.json` drops a genus from the buzz set — and the app installs it with a progress bar
and a "New models installed" toast.

D-051 (e) built a monotone gate precisely so a warning can never weaken between bundles. It runs in
`bundle.py` on the build box. The phone has no equivalent and no way to tell a real bundle from a
forged one.

Requires a user tap on Download/Update. The launch check (`checkUpdates(silent = true)`,
`AppViewModel.kt:244`) is silent and does not install.

### Fix

Sign `latest.json` and `manifest.json` with an Ed25519 key held offline; embed the public key in
the APK; verify before any file is fetched, and fail closed. Serve over TLS via `tailscale serve`
or `tailscale cert`. Remove the hardcoded default address. Full design in
`design/bundle-signing.md`.

---

## S-02 — Downgrade accepted; monotone gate not enforced on the phone {#s-02}

**Severity: Critical.** Attack path P1a. Separate from S-01 because **it needs no tampering at all**
— a bit-identical, correctly-signed older bundle defeats it, so it survives the S-01 fix unless
explicitly addressed.

### Evidence

`AppViewModel.kt:271`:

```kotlin
bundleUpdate.value = remote?.takeIf {
    installed != null && (it != installed || extras) && latest.minApp <= updater.currentVersionCode
}
```

`it != installed` — any different version is offered, including an older one. `Latest.version` is a
free-form string (`BundleModels.kt:13`), never compared ordinally. `minApp` gates *forward*
compatibility only.

`bundle.py:459-467` — the gate, build-side:

```python
if args.monotone_check or args.monotone_against:
    enforce = monotone_enforced(args.min_app)
    for k, bp in enumerate(monotone_baselines(root, args.monotone_against)):
        res = monotone_check(json.loads(bp.read_text()), new_cat, mo)
        assert_monotone(res, enforce)
```

`published_catalog()` (`bundle.py:214-226`) compares against whatever `latest.json` currently
names. Every published bundle passed the gate *against its own predecessor*. Nothing re-checks a
bundle at install time.

### Impact

Replaying bundle 0.7 to a phone on 0.9 reverts the D-051 warning rules wholesale: the carrot-family
fix (D-051 (c)), the USDA severity raises, the propagate rules, and the 254 catalog increases the
0.9 gate recorded. The app shows an older, weaker set of warnings and reports itself as healthy.
Anyone who had LAN or tailnet access at any point already has the artefact; `app_backup/0.7.2/` on
the box keeps old releases deliberately, for rollback.

### Fix

Three layers, all cheap:

1. Order `version` as a tuple of integers; refuse anything `<=` installed unless the user
   explicitly asks for a rollback in Settings.
2. Put a monotonically increasing `bundle_serial: int` in the **signed** manifest and store the
   highest serial ever seen in `SharedPreferences`. Refuse a lower serial.
3. Carry the catalog's warning digest forward: store a per-genus/per-species level summary at
   install, and refuse a bundle that lowers any of them without an explicit confirmation. This is
   the phone-side half of D-051 (e) and is the only one of the three that also catches a *forward*
   bundle that weakens a warning by mistake.

Same change for the APK path: `AppRelease.newerThan` (`BundleModels.kt:205`) is already a strict
`>`, which is correct — mirror it for bundles.

---

## S-03 — Signing key is the debug keystore with a committed password {#s-03}

**Severity: High.** Attack path P3.

### Evidence

`app/app/build.gradle.kts:31-38`:

```kotlin
signingConfigs {
    create("sideload") {
        storeFile = file("/models/ml/android/signing/transferner-sideload.keystore")
        storePassword = "android"
        keyAlias = "androiddebugkey"
        keyPassword = "android"
    }
}
```

Present in 20+ revisions across both branches (see `tools/scan_repo.sh` output). D-042 documents it
as a deliberate choice: *"a copy of the debug keystore kept at ... (SHA-256 35a2f1fd…380e)"*.

### Impact

Android's same-signature rule is the only control deciding who may replace the installed app and
inherit its data. The key is:

- a well-known keystore type with the universally-known password `android`,
- at a fixed path published in a public repo,
- on a multi-service box that also runs an unattended agent as the same user.

Anyone who reaches that filesystem — including via S-05 → RCE, or the agent in P6 — can sign an APK
that Android installs over the real one. That is persistent code execution on the phone with camera
permission, not a one-shot content swap.

`publish_apk.py:19, 37-39` pins the expected certificate SHA-256, which is good practice and
correctly implemented, but it verifies *the key that was used*, so an attacker holding the key
produces a passing APK.

### Fix

Generate a real release keystore, 4096-bit RSA or Ed25519, with a strong unique passphrase. Store
the passphrase in a password manager and read it from an env var or `local.properties` (already
gitignored), never from `build.gradle.kts`. Keep the keystore off the training box — on the
ThinkPad or on encrypted removable media — so a box compromise is not a key compromise.

**Do it now:** rotating the key requires an uninstall on every installed phone (D-042 notes this),
which costs nothing at two devices and is prohibitive later. Consider enrolling in key rotation via
`apksigner --lineage` at the same time so a future rotation does not require an uninstall.

The old key should be treated as compromised, not retired: its password is in public git history
permanently, and rewriting history does not recall clones.

---

## S-04 — Path traversal in the bundle writer {#s-04}

**Severity: High.** Attack path P2.

### Evidence

`Manifest`/`ManifestFile` fields are untrusted input deserialized straight from the server
(`BundleModels.kt:16-25`), and reach the filesystem with no validation:

| Operation | Location |
|---|---|
| `File(root, manifest.version).apply { mkdirs() }` | `BundleRepository.kt:157` |
| `HttpFetch.fetch(url, part, ...)` into `File(dir, f.path)` + `.part` | `:240-247` |
| `dst.parentFile?.mkdirs()`, `src.renameTo(dst)` | `:120-123`, `:220-223` |
| `File(dir, it.path).delete()` for unwanted variants | `:231` |
| `root.listFiles()?...?.forEach { it.deleteRecursively() }` | `:235` |

The only check anywhere on `path` is `wantedFor()` (`BundleModels.kt:23-24`), which inspects
`group`, not `path`. Compare `bundle_server.py:141`, which *does* validate its three path segments
and rejects `..` explicitly — the server is stricter about its own paths than the client is.

### Impact

A manifest entry such as:

```json
{"path": "../../../shared_prefs/transferner.xml", "bytes": 412, "sha256": "<hash of payload>"}
```

writes into app-private storage outside `filesDir/bundle/`. The SHA-256 is no obstacle: the
attacker authors the file and its hash together, and `HttpFetch.kt:31` calls `mkdirs()` on whatever
parent the path implies.

**Depth matters, and the first version of this finding got it wrong.** `path` is joined to
`dir = File(root, manifest.version)`, where `root = File(app.filesDir, "bundle")`
(`AppViewModel.kt:143`), so `dir` is `<filesDir>/bundle/<version>`:

| Path | Resolves to | Reached |
|---|---|---|
| `../x` | `<filesDir>/bundle/x` | out of the version directory |
| `../../x` | `<filesDir>/x` | out of the bundle root |
| `../../../x` | `/data/data/<pkg>/x` | the app data root — `shared_prefs` lives here |
| `../../../../x` | `/data/data/x` | outside the app sandbox; the OS refuses it |

So escaping the bundle directory takes two levels, but **reaching the real
`shared_prefs/transferner.xml` takes three**. That target is the high-value one: overwriting
`server` pins the phone to the attacker's address **permanently**, because the saved address is
probed first (`Servers.candidates`). That converts a one-time network position into persistent
control of the update channel, surviving reboots and real-server availability.

`version: ".."` is a separate mechanism, also mis-stated in the first draft. It does not point the
line 235 cleanup at a parent: `listFiles()` is called on `root`, not `dir`, so that pass only ever
walks `<filesDir>/bundle`. What it actually does is make `dir` equal `<filesDir>`, which gives
arbitrary write there *and* arbitrary delete via line 231 — and, as a side effect, deletes every
installed bundle version, since no child's name equals `..`.

### Verified on device, 2026-11-30

Android 16 (API 36), AOSP x86_64 emulator, Pixel 9 Pro profile, app 0.7.3 debug build, with
`tools/manifest_abuse_test.py serve` on the host and the app pointed at `http://10.0.2.2:8799/`.
All three declared paths were written:

```
files/
  S04_PROOF_files_dir.json                two levels   -> <filesDir>/
  bundle/
    S04_PROOF_bundle_root.json            one level    -> <filesDir>/bundle/
    0.3/   catalog.json  detector.json  head.json  manifest.json  species.json
    current.txt
shared_prefs/
  S04_PROOF.xml       61 bytes  23:11     three levels -> /data/data/<pkg>/shared_prefs/
  transferner.xml    427 bytes  23:11
```

`run-as ... cat shared_prefs/S04_PROOF.xml` returned the attacker-authored payload verbatim. The
depth table above is observed, not inferred.

**The write is not where it ends: `current.txt` was written too.** The download ran to completion —
fetch loop, commit, `current.txt` — and registered bundle `0.3` as the installed bundle. Only
afterwards did `load()` fail on the placeholder `catalog.json` and surface "bundle incomplete after
download". **There is no point in the sequence at which a hostile manifest is rejected.** The app's
first objection arrives after every file, including the one in `shared_prefs/`, is already on disk,
and after the bundle has been recorded as installed. Any validation added at load time is therefore
too late by construction; the check has to happen before `fetchFile` runs.

The harness writes `S04_PROOF.xml` rather than `transferner.xml` so that it does not clobber real
app state. A hostile manifest names `transferner.xml`, and the mechanism is identical.

Not reachable through Android's own `filesDir` sandbox into other apps, and `FileProvider` paths
(`file_paths.xml`) are narrow, so the blast radius is this app's data.

### Fix

Validate once, at deserialization, and reject the whole manifest on any violation:

```kotlin
private val SAFE_SEGMENT = Regex("""[A-Za-z0-9][A-Za-z0-9._-]{0,120}""")

fun ManifestFile.safePath(): String {
    require(path.isNotEmpty() && !path.startsWith("/") && !path.contains('\\')) { "bad path: $path" }
    val parts = path.split('/')
    require(parts.all { it.matches(SAFE_SEGMENT) && it != ".." && it != "." }) { "bad path: $path" }
    return path
}
```

plus a belt-and-braces containment check at every write site:

```kotlin
val dst = File(dir, f.path)
require(dst.canonicalPath.startsWith(dir.canonicalPath + File.separator)) { "escapes bundle dir" }
```

Apply the same to `manifest.version` (single segment, `[A-Za-z0-9][A-Za-z0-9._-]*`).
`tools/manifest_abuse_test.py` reproduces this against a sandbox directory and should be the
regression test.

---

## S-05 — Upload endpoint unauthenticated and unbounded {#s-05}

**Severity: High.** Attack path P4.

### Evidence

`bundle_server.py:139-163` — `do_POST` validates names well but authenticates nothing:

```python
def do_POST(self):
    parts = self.path.strip("/").split("/")
    if len(parts) != 3 or parts[0] != "upload" or not all(NAME.match(p) for p in parts[1:]) or ".." in self.path:
        self.send_error(400, ...)
    n = int(self.headers.get("Content-Length", "0"))
    if n <= 0 or n > MAX_BYTES: ...
    dst = d / parts[2]
    if dst.exists() and parts[2] != "observations.csv":   # ← the exemption
        ...suffix...
    data = self.rfile.read(n)                              # ← whole body into RAM, per thread
```

`:166-177` — `make_server(... bind="0.0.0.0" ...)`, `ThreadingHTTPServer`, default port 8765.
`serve_bundle.sh:20` runs it under the user's own account from `$TRANSFERNER_DATA`.
D-047 records that Tailscale's netfilter mode accepts `tailscale0` ahead of ufw, so the listener is
reachable from every tailnet node as well as the LAN.

Client side, `ObservationLog.kt:119-130` posts with no credential of any kind.

### Impact

Any LAN or tailnet node can overwrite `observations.csv` for a guessable device id
(`<model>-<6 hex>`, `AppViewModel.kt:1092-1095`), fill the disk 25 MB at a time, exhaust memory via
concurrent large bodies, or inject frames and JSONL lines into data that is explicitly earmarked to
become training negatives and pseudo-labels (D-044). It also serves the entire bundle and APK to
the same audience.

The process runs as the account that owns `/models/ml/android/signing/` (S-03) and the deploy key,
so any memory-safety or logic bug here escalates straight to P3.

### Fix

1. Bind to a specific address, not `0.0.0.0` — the tailnet IP, or `127.0.0.1` behind
   `tailscale serve`.
2. Require a shared bearer token (`Authorization:` header), stored in `local.properties` on the app
   side and in an env var on the server. Constant-time compare. Reject unauthenticated POSTs with
   401 before reading the body.
3. Stream the body to the `.part` file in chunks rather than `rfile.read(n)`; enforce a per-device
   daily byte quota and a global free-space floor.
4. Drop the `observations.csv` overwrite exemption — append-with-dedupe, or write
   `observations.<timestamp>.csv` and merge offline.
5. Run it as a dedicated unprivileged user with write access only to `field_logs/` and read-only
   access to `bundle/`. A systemd unit with `ProtectSystem=strict`, `ReadWritePaths=`, `NoNewPrivileges=`,
   `PrivateTmp=` gets most of this for free.

(5) is the one that matters most: it is what stops this from being a path to the signing key.

---

## S-06 — Cleartext permitted app-wide; hardcoded default server {#s-06}

**Severity: Medium.** Enabler for S-01.

### Evidence

`res/xml/network_security_config.xml:4-6`:

```xml
<network-security-config>
    <base-config cleartextTrafficPermitted="true" />
</network-security-config>
```

`base-config` applies to **every** destination, not just the bundle server. Combined with
`Prefs.kt:110`'s `http://192.168.1.69:8765/`, which is probed on every launch and every Send.

### Impact

On any foreign network using 192.168.1.0/24 — the most common consumer range in the US — a host at
.69 answering `latest.json` within 4 s becomes a candidate server (T4). The app labels it "home
network" in Settings (`Servers.label`, `:24`), because the label is derived from the address
pattern, not from any proof of identity. That label is actively misleading in exactly the situation
where it matters.

### Fix

Scope cleartext to the real server and nothing else:

```xml
<network-security-config>
    <base-config cleartextTrafficPermitted="false" />
    <domain-config cleartextTrafficPermitted="true">
        <domain includeSubdomains="false">box.<tailnet>.ts.net</domain>
    </domain-config>
</network-security-config>
```

Better: terminate TLS with `tailscale cert` and set `cleartextTrafficPermitted="false"` outright.

Remove `DEFAULT_SERVER`; make Setup require an explicit address on first run (it already has the
field, `SetupScreen.kt:82`). Derive `Servers.label` from *which candidate answered and verified*,
not from string matching.

---

## S-07 — Unattended agent, auto permissions, public push {#s-07}

**Severity: Medium** (unverified — could be High). Attack path P6.

### Evidence

`overnight.sh:57-66`:

```bash
(cd "$REPO" && timeout "$ROUND_TIMEOUT" "$CLAUDE" -p "$prompt" --permission-mode auto --output-format text < /dev/null)
```

Up to `MAX_ROUNDS=8` rounds a night, `ROUND_TIMEOUT=5400`s each. `ops/prompt.md` instructs each
round to read job logs and `DECISIONS.md`, do work, commit, and `git push`.
`OVERNIGHT.md:41` — *"commit to `setup/data-pipeline` only, then `git push`, which uses the deploy
key"*, to `github.com/CyberneticMedic/Transferner` (public). `OVERNIGHT.md:37-39` directs the agent
to scrape external sites.

`q.sh:16-22` constrains queued **command lines** but not the code they execute:

```bash
local re='^python -m transferner\.[a-z0-9_.]+( .*)?$'
```

and `overnight.sh:49` runs them from the committed branch in a worktree.

### Impact

Text crossing B1 (a scraped extension page, a filename, a log line echoing fetched content) reaches
an agent that can write code, commit it, run it, and push to a public repo. Guardrails are prose in
`CLAUDE.md`/`OVERNIGHT.md`, not enforcement. The box holds the signing key, the deploy key, the
media stack, Docker, and the game servers.

I could not verify the actual permission configuration — `~/.claude/` is outside this checkout — so
this is scoped on the script alone.

### Fix

1. **Verify first:** dump the effective permission set and the deploy key's scope. If the deploy
   key has write access to `main`, narrow it to the `setup/data-pipeline` branch, or move to a
   push-only token with branch protection on `main`.
2. Run the loop as a dedicated user with no read access to `/models/ml/android/signing/` and no
   ambient credentials beyond the deploy key.
3. Egress allowlist for the loop's user: GBIF, HF, the extension sites, GitHub. Nothing else.
4. Treat scraped content as data: cache to disk, and have the agent read from the cache through a
   parser, rather than reading raw pages into its context.
5. `gitleaks` + a diff-size check as a pre-push hook on that user's account.
6. Treat `ops/OVERNIGHT.md` as public, because it is.

---

## S-08 — Build supply chain {#s-08}

**Severity: Medium.** Attack path P5.

### Evidence

- `pyproject.toml:7-15` — lower bounds only, no lockfile anywhere in the repo.
- `configs/bioclip.yaml:3` `hf_hub: hf-hub:imageomics/bioclip-2.5-vith14`;
  `configs/detector.yaml:13` `pseudo_labeler: google/owlv2-base-patch16-ensemble`;
  `configs/detector.yaml:6` `backbone: mobilenetv4_conv_medium.e500_r256_in1k`. No `revision=` at
  any `from_pretrained` / `create_model_and_transforms` call site
  (`models/bioclip.py:28`, `data/pseudo_boxes.py:218-219`, `export/litert.py:143`).
- `scripts/fetch_negatives.sh:23-26` — COCO train2017 (~19 GB) and annotations over plain
  `http://images.cocodataset.org`, no checksum; Places365 and Open Images over HTTPS, no checksum.
- `DATA.md:14` claims ToL/BioCLIP commit hashes land in `sources.json`; nothing verifies them.

### Impact

A tampered negative set is the quiet route to A1: those plant-free frames train the presence gate,
and the gate decides whether boxes and the toxic row render at all. An unpinned HF revision means a
model can change under you between runs, which is both a security and a reproducibility problem for
A6 — the efficiency numbers in `results/EFFICIENCY.md` and the proposal assume fixed weights.

`torch.load` is used throughout but only on self-produced checkpoints, and torch 2.14 defaults to
`weights_only=True`. Not exploitable today; it becomes S-08a the moment a checkpoint comes from
elsewhere.

### Fix

- `uv lock` committed, and `uv sync --frozen` in the documented setup.
- Pin every HF model by commit SHA in the config and pass `revision=` at each call site.
- Record a SHA-256 for each bulk download in a `checksums.txt` next to `fetch_negatives.sh`;
  verify after download, fail the script on mismatch. Switch COCO to HTTPS.
- Keep `weights_only=True` explicit at every `torch.load`, so a future torch default change or an
  externally-sourced checkpoint doesn't silently open it up.

---

## S-09 — Walk recording on by default {#s-09}

**Severity: Medium.** Attack path P7.

### Evidence

`Prefs.kt:91-93`:

```kotlin
var recordWalks: Boolean
    get() = sp.getBoolean("record_walks", true)
```

`WalkRecorder.kt:16` — `maxBytes = 1_500_000_000L`; `:62-69` keeps a JPEG per frame;
`app/README.md:17-19` — *"a JPEG a second ... uploaded with the log"*.
`ObservationLog.kt:22` — the CSV header carries `latitude`/`longitude`, empty today
(`:39` writes `""`), wired for D-014.

### Impact

Default-on collection of roughly one outdoor photo per second, up to 1.5 GB, uploaded to the
endpoint in S-05. Contents include people, vehicles, and neighbouring property. When D-014's GPS
priors land, the same upload becomes a geotagged record of foraging sites and movement — on an
unauthenticated endpoint, for a user who has specifically built the rest of their infrastructure to
avoid third-party data exposure.

### Fix

Default `record_walks` to **false** and ask on first walk-mode start, explaining what is kept and
for how long. Add a retention cap (delete frames older than N days after successful upload — note
the server-side delete constraint). Before adding location: decide the coarsening policy up front
(round to ~1 km, or record state/month only, which is all the D-014 priors actually need) and
strip EXIF from uploaded JPEGs. Fix S-05 first regardless.

---

## S-10 — SSRF and decompression-bomb surface in the downloader {#s-10}

**Severity: Low.**

### Evidence

`data/download.py:175-178`:

```python
r = session("image").get(u, timeout=(10, 60), stream=True)
if r.status_code in (403, 404) and u != url:
    r = session("image").get(url, timeout=(10, 60), stream=True)
```

`u = fetch_url(url)` derives from publisher-supplied `source_url` in the GBIF/ToL catalogs.
`requests` defaults: redirects followed, any scheme `requests` supports, no private-IP filter.
`:48` — `Image.MAX_IMAGE_PIXELS = 200_000_000` (Pillow's default guard is ~89 M).
`openimages_plants.py:65, 95` and `negatives.py:182` use bare `urllib.request.urlopen` on
URLs built from downloaded CSVs.

### Impact

A crafted catalog row can aim a request at the box's own LAN, including `192.168.1.69:8765`, the
media stack, or Docker's API if it is exposed. `MAX_BYTES` caps the body, so this is probe-and-blind
rather than exfiltration, and the result is only stored as an image. The Pillow limit raise applies
to ~2.7 M attacker-influenceable images; a bomb costs RAM on the box, not correctness.

### Fix

A small `safe_get()` in `utils/http.py`: allowlist `https`/`http` schemes, resolve the hostname and
reject RFC1918/loopback/link-local/ULA before connecting, cap redirects at 3 and re-check each hop,
and reject non-image content types. Use it from all three download modules. Keep
`MAX_IMAGE_PIXELS` raised if the pipeline needs it, but wrap decode in a try/except that records
and moves on — which `download.py:206-208` already does.

---

## S-11 — Repo hygiene {#s-11}

**Severity: Low.**

### Evidence and fixes

- **No `.gitattributes`.** The repo now has a Windows checkout (`C:\Users\...\OneDrive\Desktop\Transferner`).
  Git's autocrlf will rewrite `scripts/*.sh` and `gradlew` with CRLF endings and break them on the
  training box. Add:
  ```
  * text=auto eol=lf
  *.bat text eol=crlf
  *.sh text eol=lf
  gradlew text eol=lf
  *.keystore binary
  *.jks binary
  ```
- **Clone lives in OneDrive.** OneDrive syncs untracked files (any keystore dropped in the folder
  goes to Microsoft's cloud) and is a known cause of `.git` corruption. Move to `C:\dev\Transferner`.
- **`.gitignore` has no secret patterns.** Add `*.jks`, `*.keystore`, `*.p12`, `*.pem`, `*.key`,
  `.env`, `keystore.properties`, `**/local.properties`. `app/.gitignore` covers `local.properties`
  at the app level only.
- **Tailnet names ship in the APK.** `build.gradle.kts:27` compiles `transferner.tailnet` into
  `BuildConfig.TAILNET_SERVERS`; `Servers.kt:19` reads it. Gitignoring `local.properties` keeps the
  names out of the repo but not out of the APK served unauthenticated from the index page. Low
  impact while the tailnet requires a key, but it is not the secret the comment implies.
- **`results/tables/*.csv` and `DECISIONS.md` are public** and describe the box's internals,
  schedule, and addresses in detail. That is a deliberate choice; just make it a conscious one.
