# Threat model

App 0.7.3 (versionCode 14), bundle 0.9, server as in `scripts/bundle_server.py`. 2026-11-30.

## 1. What is actually worth protecting

Ranked by what a failure costs, not by how interesting the component is.

| # | Asset | Why it matters | Failure looks like |
|---|---|---|---|
| A1 | **The toxicity warning path** — `catalog.json` trait rows, `tuning.json` thresholds, `forage.json` buzz tiers, and the live model that drives them | This is the only asset whose compromise can hurt a person. The app's own framing is that it never says "safe"; the warning row is the safety signal (D-051) | A plant that should read "Possibly poisonous" reads clean, and someone eats it |
| A2 | **APK signing key** (`/models/ml/android/signing/transferner-sideload.keystore`) | Android's same-key rule is the only thing that decides who may replace the installed app and keep its data | Anyone who holds it can push an app update to the phone |
| A3 | **The training box** | Holds the key above, the deploy key, >10 TB of data, the game servers, and the media stack. Also runs an unattended agent with auto-approved permissions | Lateral movement from a 200-line HTTP server into everything |
| A4 | **Field log + walk recordings** | Photos taken on walks, roughly one a second, up to 1.5 GB per phone, uploaded unauthenticated | Bystanders, neighbours' property, and (once location lands) foraging spots in a world-readable directory |
| A5 | **Training-data integrity** | Scraped photos, OWLv2 pseudo-boxes, uploaded field observations, cited trait rows | A poisoned corpus silently lowers the warning rate — A1 by a slower route |
| A6 | **Research integrity** | `results/tables/*.csv`, `DECISIONS.md`, the proposal | Published numbers that can't be reproduced or were computed on tampered inputs |

A1 is the asset. Everything else matters mostly because it is a route to A1.

## 2. Trust boundaries

```
                        ┌──────────────────────────────────────────────┐
   public internet ──1──▶│  training box (RX 7900 XTX, user account)    │
   (GBIF, iNat, HF,      │                                              │
    COCO, Places,        │   data pipeline ──▶ artifacts ──▶ bundle.py  │
    Open Images,         │                                     │        │
    NC State, USDA)      │   overnight.sh: claude -p            │        │
                        │     --permission-mode auto ──2──▶ git push   │
                        │                                     │        │
                        │   signing keystore (pw "android")    │        │
                        │   deploy key                         ▼        │
                        │                        $TRANSFERNER_DATA/bundle/
                        └───────────────────────────┬──────────────────┘
                                                    │ 3
                       bundle_server.py :8765, 0.0.0.0, plain HTTP, no auth
                                                    │
                        ┌───────────────────────────┴──────────────────┐
                        │ LAN 192.168.1.0/24          tailnet (WireGuard)│
                        └───────────────────────────┬──────────────────┘
                                                    │ 4
                                            ┌───────▼────────┐
                                            │  phone (app)   │
                                            │ filesDir/bundle│──5──▶ upload/
                                            └────────────────┘
```

**B1 — public web → training box.** Scraped pages, images, parquet catalogs, model weights. All
attacker-influenceable to some degree: a GBIF/iNat record's `source_url` is publisher-supplied,
HF model names are unpinned, COCO comes over plain HTTP.

**B2 — agent → public repo.** `overnight.sh` runs `claude -p --permission-mode auto`, reads
scraped pages and job logs, commits, and pushes over a deploy key to a public GitHub repo. Content
crossing B1 reaches an agent that can write code and publish it.

**B3 — training box → network.** The server binds `0.0.0.0`. Tailscale's netfilter mode accepts
`tailscale0` ahead of ufw (D-047), so the listener is exposed to the LAN *and* every tailnet node.
No authentication in either direction.

**B4 — network → phone.** The phone trusts whatever answers first at a probed address. There is no
server authentication of any kind: plain HTTP, no TLS, no signature, no pinning.

**B5 — phone → server.** Unauthenticated POST into a directory on the training box.

The interesting property of this topology: **B4 and B5 are the same trust level as B3**, and B3 is
"anyone on the LAN or the tailnet." There is no point in the chain where the phone and the server
prove anything to each other.

## 3. Adversaries

Ordered by how plausible they are against this specific deployment, not by capability.

| ID | Who | Position | Capability | Plausibility |
|---|---|---|---|---|
| T1 | **Hostile LAN node** — compromised IoT device, guest phone, a roommate's laptop | Same 192.168.1.0/24 | Answer at `192.168.1.69:8765` before the real box; ARP spoof; or simply occupy that IP when the box is down | Moderate. The address is hardcoded in a public repo |
| T2 | **Compromised tailnet node** | Inside the WireGuard mesh | Full reach to port 8765 from anywhere; write to the upload endpoint; read the whole bundle | Moderate. The tailnet spans the cabin, the media stack, the family ThinkStation, a backup node at a relative's house, and the phone |
| T3 | **Upstream data publisher / anyone who can get an image indexed** | B1 | Supply a crafted image, a `source_url` pointing anywhere, or text that reaches the agent loop | Low per-attempt, but the pipeline pulls ~2.7M images and scrapes extension sites |
| T4 | **Foreign network** the phone joins | Any café/campus/hotel Wi-Fi on 192.168.1.0/24 | Stand up a host at .69:8765 and answer the launch probe | Low but non-zero; 192.168.1.x is the most common consumer range in the US |
| T5 | **Repo reader** | Public GitHub | Read everything: the default server address, the keystore password, the signing-key path, the exact update protocol, the journal | Certain. The repo is public by choice |
| T6 | **Future app user** (if this ships beyond the two test phones) | Owns the device | Trivially reads the APK, extracts the tailnet names, points the app anywhere | Not yet, but D-019 contemplates shipping |

T1 and T2 are the ones to design against. T5 is not an attacker so much as a multiplier: it hands
T1–T4 the entire protocol spec and the default target address for free.

## 4. Attack paths

### P1 — Warning suppression via the update channel (A1, critical)

1. T1/T2/T4 answers at a probed address before the real server (`Servers.firstReachable`,
   candidates = saved address, then `192.168.1.69:8765`, then the tailnet names compiled into the
   APK).
2. The app fetches `latest.json`, `manifest.json`, `species.json` over plain HTTP. Every hash the
   app checks comes from the same response chain, so the SHA-256 manifest proves only that the
   bytes arrived intact from *whoever answered*.
3. The attacker serves a bundle whose `catalog.json` drops the toxic rows for a target genus, or
   whose `tuning.json` raises the presence gate so the warning row never renders, or whose
   `forage.json` moves a poisonous genus out of the buzzing set.
4. The monotone gate that exists specifically to stop warnings from weakening (`bundle.py`,
   D-051 (e)) runs **on the build box before publishing**. The phone does not re-run it and has no
   way to. The app accepts whatever it is handed.

Preconditions: network position, and the user tapping Download or Update (the app checks silently
at launch but does not auto-install). Not remote-no-click, but one tap is a low bar for a tool
whose whole purpose is telling you whether a plant will hurt you.

**Variant P1a — downgrade.** `AppViewModel.kt:271` offers an update when the remote version is
`!= installed`, not `>`. Serving genuine, correctly-hashed bundle 0.7 to a phone on 0.9 is
accepted. No tampering needed — just a copy of an older published bundle, which anyone who had LAN
or tailnet access at any point already has. This defeats the monotone gate completely: every old
bundle was monotone-valid *at its own time*, and the gate only ever compares forward.

### P2 — Path traversal in the bundle writer (A1 → app integrity, high)

`ManifestFile.path` and `Manifest.version` are attacker-controlled strings that flow unvalidated
into filesystem operations:

- `File(root, manifest.version)` — `BundleRepository.kt:157`
- `File(dir, f.path)` in `fetchFile`, `repairInstalled`, the commit loop, and the cleanup delete
- `manifest.files.filter { !it.wantedFor(...) }.forEach { File(dir, it.path).delete() }` — line 231
- `root.listFiles()?.filter { ... }?.forEach { it.deleteRecursively() }` — line 235

A manifest entry with a `../` prefix writes outside the bundle directory into the app's private
data. The payload still has to match the declared SHA-256, but the attacker authors both, so that
is not a constraint.

`dir` is `<filesDir>/bundle/<version>`, so two levels (`../../x`) reach `<filesDir>` and three
(`../../../x`) reach `/data/data/<pkg>/`, where `shared_prefs` lives. Overwriting
`shared_prefs/transferner.xml` lets the attacker pin `server` to their own address permanently —
the saved address is probed *first*, so the phone stops looking for the real server. That is the
step that turns a one-time network position into a persistent hold on the update channel.

`version: ".."` is a different mechanism: it makes `dir` equal `<filesDir>`, giving arbitrary write
and arbitrary delete (line 231) there, and wiping every installed bundle version as a side effect.
It does not escape above `filesDir`, because the line 235 cleanup lists `root`, not `dir`.

**Confirmed on a device, 2026-11-30** (API 36 AOSP emulator, app 0.7.3): all three depths were
written, including `shared_prefs/`, and the bundle was committed and recorded in `current.txt`
before the app raised any objection. The first complaint came from `load()`, after every write had
landed. See `FINDINGS.md#s-04` for the observed filesystem state and the depth table.

### P3 — Signing key compromise → persistent app control (A2, high)

The keystore is a copy of the Android debug keystore, password `android`, keyAlias
`androiddebugkey`, committed in `build.gradle.kts` across every revision in history. The key file
lives on the shared training box at a fixed path named in the public repo. Anyone who reaches the
box's filesystem — including the overnight agent, which runs as the same user — can sign an APK
that Android will install over the real one, keeping all app data. There is no second factor:
`publish_apk.py` checks the certificate SHA-256, but an attacker with the key produces that exact
certificate.

Note the asymmetry with P1: a bundle swap is a one-shot content attack, while a signed APK is
persistent code execution on the phone.

### P4 — The unauthenticated upload endpoint (A3, A4, A5, high)

`POST /upload/<device>/<file>` has no authentication, no rate limit, and no quota.
`bundle_server.py` binds `0.0.0.0:8765` by default and Tailscale's netfilter mode puts it ahead of
ufw. Any LAN or tailnet node can:

- **Overwrite `observations.csv`** for any device id. It is the one filename explicitly exempted
  from the never-overwrite rule (`bundle_server.py:151`), because the app re-sends it whole. Device
  ids are guessable: `<model>-<6 hex>`, and the model string is in the device reports.
- **Fill the disk.** 25 MB a request, unbounded requests, `ThreadingHTTPServer` with
  `data = self.rfile.read(n)` reading the whole body into memory per thread.
- **Poison future training.** Uploads are explicitly collected to become training negatives and
  pseudo-labels (`WalkRecorder` docstring, D-044). Injected frames and JSONL lines feed A5.
- **Read everything served.** The bundle directory, the APK, and the index page are world-readable
  to the same audience.

It runs as the account that owns the signing key and the deploy key, which makes any RCE here a
direct path to P3.

### P5 — Supply chain into the build (A5, A6, medium)

- No lockfile; `pyproject.toml` pins only lower bounds. `configs/` references HF models by floating
  name (`imageomics/bioclip-2.5-vith14`, `google/owlv2-base-patch16-ensemble`,
  `timm/mobilenetv4_conv_medium...`) with no `revision=`. `DATA.md` says ToL/BioCLIP commit hashes
  are recorded in `sources.json`, but nothing verifies them at load.
- `fetch_negatives.sh` pulls ~21 GB of COCO over plain `http://images.cocodataset.org` with no
  checksum, plus Places365 and Open Images over HTTPS with no checksum. These are exactly the
  plant-free negatives that teach the presence gate "no plant here" — the gate that decides whether
  a warning renders at all (`app/README.md`, live loop). A swapped negative set is a quiet route to
  A1.
- The image downloader follows publisher-supplied URLs (`download.py`, `fetch_url(url)`) with
  `requests` defaults: redirects followed, no scheme allowlist, no private-IP rejection. SSRF
  surface against the box's own LAN, including `192.168.1.69:8765`.
- `Image.MAX_IMAGE_PIXELS = 200_000_000` raises Pillow's decompression-bomb guard 8× above default
  on attacker-supplied images.
- `torch.load` is used widely but only on self-produced checkpoints, and torch 2.14 defaults to
  `weights_only=True`. Not a finding today; it becomes one the moment a checkpoint arrives from
  anywhere but the box.

### P6 — Prompt injection into the unattended agent (A3, A6, medium)

`overnight.sh:63` runs `claude -p "$prompt" --permission-mode auto` in the repo, up to 8 rounds a
night, each up to 90 minutes. The round prompt instructs it to read job logs, `DECISIONS.md`, and —
per the Web rules in `OVERNIGHT.md` — scrape extension sites. It then commits and `git push`es over
a deploy key to a **public** repo.

The injection surface is any text that reaches the agent from B1: a scraped NC State or USDA page,
a filename, a crafted image's EXIF, a job log line echoing fetched content. The exfiltration
surface is the public push. `q.sh`'s regex constrains the *command line* of queued jobs
(`python -m transferner.<module>`, no shell metacharacters) but not the *code* those modules
contain — and the agent is instructed to commit code and queue jobs that run it from the
committed branch.

The box also holds the signing key, the deploy key, the media stack, Docker, and the game servers,
and `CLAUDE.md` guardrails are prose, not a sandbox.

I have not seen the actual permission configuration (`~/.claude/` is outside the checkout), so the
real blast radius of `--permission-mode auto` here is unverified. That verification is the first
item in `REMEDIATION.md` for this path.

### P7 — Privacy exposure of walk data (A4, medium)

`recordWalks` defaults to **true** (`Prefs.kt:92`). A walk writes one JSON line per analysed frame
and roughly one JPEG per second, up to 1.5 GB, then uploads all of it on Send. The photos are
outdoor frames from wherever the user walks: other people, neighbouring property, vehicles, the
inside of the cabin property. `ObservationLog`'s CSV already carries `latitude`/`longitude`
columns, empty today but wired for D-014's GPS priors. The moment location lands, the upload
becomes a geotagged record of foraging sites and movement patterns on an unauthenticated endpoint.

### P8 — Information disclosure via the public repo (T5, low but multiplying)

`README.md` names the GitHub repo as public. The repo publishes: the default server address and
port, the complete update protocol, the keystore path and its password, the device-id scheme, the
upload URL shape, the 25 MB limit and the `observations.csv` overwrite exemption, and — in
`ops/OVERNIGHT.md` — a running journal of what is running on the box and when. `local.properties`
is correctly gitignored so the tailnet names stay out, but those names are compiled into
`BuildConfig.TAILNET_SERVERS` in every APK served to anyone who opens the index page.

## 5. What the design already gets right

Worth stating, because the fixes should not break these:

- Hash-and-size verification on every bundle file before it is renamed into place, with the hash
  seeded correctly across resumes (`HttpFetch.fetch`) — this is genuinely careful code.
- A failed or killed update never leaves a half-installed bundle: files move only at the commit,
  with move-back on failure and `repairInstalled` on load (D-050/D-051).
- `allowBackup=false`; only `MainActivity` exported; `FileProvider` not exported; no WebView, no
  `DexClassLoader`, no `Runtime.exec`, no reflection-based loading anywhere in the app.
- Upload filenames are strictly validated (`^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$`, three path
  segments, explicit `..` check) — the server's own path handling is sound, which makes the client
  side's lack of the same check more conspicuous.
- `publish_apk.py` enforces a monotonically increasing `versionCode` and refuses an APK not signed
  with the expected certificate.
- The trait policy — cited sources only, more-toxic-wins, never assert from model knowledge, and a
  build-time gate that fails the build if any warning would weaken — is a well-designed safety
  control. The problem is purely that it is enforced in one place the attacker isn't.

## 6. Residual risk accepted for the prototype

Documented so the next review doesn't re-litigate them:

- Two phones, one user, one LAN. Nothing here is shipped to third parties yet.
- Plain HTTP inside the tailnet travels over WireGuard, so T2 requires a compromised *node*, not a
  passive listener.
- The app requires a user tap for every install; nothing auto-applies.
- No location data is collected today.

None of these hold if the app ships (D-019) or if a tailnet node is compromised.
