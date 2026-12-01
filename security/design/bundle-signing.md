# Design: signed bundles and rollback protection

Fixes S-01 and S-02. Written to drop into app 0.8 / bundle 1.0 with the smallest possible change to
`BundleRepository`, which is careful code worth disturbing as little as possible.

## Goal

The phone must be able to tell "this bundle came from the build box" from "this bundle came from
whoever answered the probe first", and must refuse anything older than what it already has. Neither
property should depend on the transport.

TLS alone does not achieve this: it authenticates the *connection*, so a bundle copied off the
server and replayed by any node with a valid cert for its own name still passes. Signing the
*artefact* is what binds the content to the build box. TLS is still worth having (0.2 in the plan)
but it is defence in depth, not the fix.

## Keys

| Key | Algorithm | Lives | Used by |
|---|---|---|---|
| Bundle signing key | Ed25519 | Offline — same encrypted removable media as the release keystore, **not** on the training box | `bundle.py` at publish, manually |
| Bundle public key | Ed25519 | Compiled into the APK via `buildConfigField` | `BundleRepository` |

Ed25519: 64-byte signatures, 32-byte public key, `java.security.Signature` has supported it since
API 30 — and `minSdk` is 29. For 29, fall back to BouncyCastle, or raise `minSdk` to 30 (worth
checking whether any target phone is actually on 29; the Moto G Power 2025 and Pixel 9 Pro are
not).

Deliberately **not** reusing the APK signing key: different lifetimes, different exposure, and the
bundle key should be usable by a publish step without unlocking the release keystore.

## Wire format

Detached signatures, so old apps that ignore the `.sig` files keep working during rollout.

```
bundle/
  latest.json
  latest.json.sig          base64 Ed25519 over the exact bytes of latest.json
  0.9/
    manifest.json
    manifest.json.sig      base64 Ed25519 over the exact bytes of manifest.json
    catalog.json
    ...
  app.json
  app.json.sig
```

`latest.json` gains two fields, both inside the signed bytes:

```json
{
  "version": "1.0",
  "manifest": "1.0/manifest.json",
  "min_app": 15,
  "serial": 12,
  "manifest_sha256": "a1b2c3..."
}
```

- `serial` — monotonic integer, incremented by `bundle.py` on every publish. This is the rollback
  anchor; `version` stays a human string.
- `manifest_sha256` — binds `latest.json` to one specific manifest, so a valid `latest.json` cannot
  be paired with a different (also validly signed, but older) manifest.

The manifest itself already lists every file with `bytes` + `sha256`, so signing `manifest.json`
transitively covers the whole bundle. No per-file signatures needed.

## Verification order on the phone

Strict, and every step fails closed:

1. Fetch `latest.json` and `latest.json.sig`. Verify the signature over the raw bytes **before
   parsing JSON**. Any failure — bad signature, missing `.sig`, malformed base64, HTTP error — aborts
   with "could not verify the update server". No fallback path exists.
2. Parse. Check `serial > installedSerial` (see below). Check `min_app <= versionCode`.
3. Fetch `manifest.json` + `.sig`. Verify the signature. Verify `sha256(manifest.json) ==
   latest.manifest_sha256`.
4. Parse the manifest. **Validate every `path` and `version`** per S-04 before any filesystem
   operation.
5. Only now fetch files. Existing per-file size + SHA-256 checks are unchanged and still correct —
   they now chain to a signature instead of to nothing.

The existing code structure makes this a small change: steps 1 and 3 replace the two `text()` calls
in `downloadLocked` (`BundleRepository.kt:148-152`) and the one in `remoteLatest` (`:91-94`).

```kotlin
/** Fetches [name] and [name].sig; returns the body only if the signature verifies. */
private fun verifiedText(base: String, name: String): String {
    val body = fetchBytes(base + name)
    val sig = Base64.decode(fetchBytes(base + "$name.sig").decodeToString().trim(), Base64.DEFAULT)
    if (!Ed25519.verify(BuildConfig.BUNDLE_PUBKEY, body, sig))
        throw IOException("could not verify $name: this is not the real bundle server")
    return body.decodeToString()
}
```

No `catch` around the verify that continues. No config flag that disables it. If a debug build needs
a different key, give it a different `buildConfigField` value, not a bypass.

## Rollback protection

```kotlin
// Prefs.kt
var highestSerial: Long
    get() = sp.getLong("highest_serial", 0)
    set(v) { sp.edit().putLong("highest_serial", maxOf(v, highestSerial)).commit() }
```

Written at the end of `downloadLocked`, alongside `current.txt`. The `maxOf` in the setter means it
never moves backwards even if some other path writes it.

`AppViewModel.kt:271` becomes:

```kotlin
bundleUpdate.value = latest?.takeIf {
    it.serial > prefs.highestSerial && it.minApp <= updater.currentVersionCode ||
    (it.serial == prefs.highestSerial && extras)      // same bundle, new app:N files
}?.version
```

The `extras` case preserves today's "same version, newly usable files" behaviour (D-045) without
reopening the downgrade.

**Deliberate rollback** stays available in Settings → Updates → "Install an older bundle", behind a
confirmation that names the version and says warnings may be weaker. It sets a one-shot
`allowSerial` that the next download honours and then clears. Without this, a bad publish strands
the phone — and `app_backup/0.7.2/` exists precisely because rollback has been needed.

## Phone-side monotone check (the part that catches honest mistakes)

Signing stops a hostile bundle. It does not stop a *correctly signed* bundle that weakens a warning
because the build-side gate wasn't run. Since the gate is the project's stated safety invariant,
enforce it where it can't be skipped.

At install, derive and store a compact digest from `catalog.json`:

```
warnings_digest = {
  species_rank:  class_idx -> banner rank (0..3),
  genus_level:   genus     -> live level (0..2),
  buzz:          set of buzzing genus indices,
}
```

On the next install, compare before committing. If any species rank, genus level, or buzz-set
membership *falls*, refuse and report which. Same comparison `monotone_check` already does
(`bundle.py:149-206`) — reimplement the three lookups in Kotlin against the already-parsed
`Catalog`, and reuse `tests/fixtures/warning_parity.json` to prove the Kotlin and Python agree,
exactly as the existing warning-parity test does.

Cost: one pass over 4,411 species at install, a few hundred KB in `SharedPreferences`.

## `bundle.py` changes

```python
ap.add_argument("--sign-key", default=os.environ.get("TRANSFERNER_BUNDLE_KEY"),
                help="path to the Ed25519 private key; required unless --no-publish")
ap.add_argument("--serial", type=int, required=True,
                help="monotonic publish serial; must exceed the published latest.json's")
```

- Refuse to publish without a key. `--no-publish` (staging) may skip signing, but then
  `latest.json` is not written, so a staged bundle can never become live unsigned.
- Refuse a `--serial` not greater than the currently published one — the same shape as
  `publish_apk.py:42-43`'s `versionCode` check, which already gets this right.
- Sign after the manifest is final, write `.sig` files atomically alongside, then swap
  `latest.json` last (the existing `tmp.replace()` pattern at `:543-545`).

`publish_apk.py` gets the same treatment for `app.json`.

## Rollout

1. Build app 0.8 with the public key and verification, **with signature checking mandatory**.
2. Build bundle 1.0 signed, `min_app = 15` (0.8's versionCode), `serial = 1`.
3. Publish app 0.8 first, via the existing unsigned path — this is the last unsigned update, and it
   is the one that closes the hole. Verify the APK's SHA-256 by hand against the build box before
   installing.
4. Install 0.8 on both phones, then download bundle 1.0.
5. Keep serving 0.9 unsigned until both phones are on 0.8, then remove it.

Step 3 is a trust-on-first-use moment and there is no way around it; do it on the LAN, at home, with
a hand-checked hash.

## What this does not fix

- A compromised **build box** signs valid bundles, if the key is ever loaded there. Hence: key
  offline, publish is a manual step.
- A compromised **phone** — out of scope.
- The APK signing key (S-03) is a separate control with a separate rotation.
- Availability: a hostile node can still answer the probe and serve garbage. The phone now refuses
  it, which is the correct outcome, but Setup should say "could not verify the server" rather than a
  generic network error, so the user can tell the two apart.
