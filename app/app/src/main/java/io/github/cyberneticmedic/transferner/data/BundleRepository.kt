package io.github.cyberneticmedic.transferner.data

import io.github.cyberneticmedic.transferner.core.BundleJson
import io.github.cyberneticmedic.transferner.core.Catalog
import io.github.cyberneticmedic.transferner.core.DetectorMeta
import io.github.cyberneticmedic.transferner.core.FocusMeta
import io.github.cyberneticmedic.transferner.core.ForageMeta
import io.github.cyberneticmedic.transferner.core.Tuning
import io.github.cyberneticmedic.transferner.core.HeadMeta
import io.github.cyberneticmedic.transferner.core.Latest
import io.github.cyberneticmedic.transferner.core.Manifest
import io.github.cyberneticmedic.transferner.core.ManifestFile
import io.github.cyberneticmedic.transferner.core.SpeciesModelMeta
import io.github.cyberneticmedic.transferner.core.SpeciesModels
import java.io.File
import java.io.IOException
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

data class Progress(val doneBytes: Long, val totalBytes: Long, val file: String, val variant: String = "")

class BundleFiles(
    val dir: File,
    val manifest: Manifest,
    val variant: String,                         // the species-model variant installed on this phone
    val detector: DetectorMeta,
    val speciesModels: SpeciesModels,
    val head: HeadMeta,
    val catalog: Catalog,
    val focus: FocusMeta? = null,               // optional (bundle 0.3+): the live focus chip's categories
    val tuning: Tuning = Tuning(),              // optional (bundle 0.6+): thresholds; defaults otherwise
    val forage: ForageMeta? = null,             // optional (bundle 0.6+): walk-mode target genera
) {
    val species: SpeciesModelMeta get() = speciesModels[variant] ?: error("variant $variant not in species.json")
}

/**
 * The model bundle (src/transferner/export/bundle.py) under filesDir/bundle/<version>/. Downloads
 * latest.json -> manifest.json -> species.json, lets the caller pick a species-model variant for this
 * phone, then fetches the common files plus that variant's files only. Every file's SHA-256 is checked
 * against the manifest before it is renamed into place; files already present with the right size and
 * hash are kept, and a partly fetched file is resumed with an HTTP Range request (D-051), so an interrupted
 * download, or a switch to another variant, resumes where it stopped.
 */
/** [appVersion]: this app's versionCode; files grouped "app:<N>" are fetched and used only when it is >= N. */
class BundleRepository(private val root: File, private val appVersion: Long = Long.MAX_VALUE) {
    private val current = File(root, "current.txt")          // "<version> <variant>"

    fun installed(): Pair<String, String>? {
        val t = current.takeIf { it.exists() }?.readText()?.trim()?.split(" ") ?: return null
        return if (t.size == 2) t[0] to t[1] else null
    }

    fun load(): BundleFiles? {
        val (v, variant) = installed() ?: return null
        val dir = File(root, v)
        val mf = File(dir, "manifest.json").takeIf { it.exists() } ?: return null
        val manifest = BundleJson.decodeFromString<Manifest>(mf.readText())
        // not while a download (from this or an earlier screen of the app) is moving files between the directories
        if (LOCK.tryLock()) try { repairInstalled(dir, manifest, variant) } finally { LOCK.unlock() }
        // files every app needs must be complete; "app:<N>" files are extras (an app updated after the bundle
        // was downloaded lacks them until missingExtras() offers the same bundle again)
        if (manifest.files.filter { it.wantedFor(variant, 0) }.any { File(dir, it.path).length() != it.bytes }) return null
        val have = { path: String -> manifest.files.any { it.path == path && it.wantedFor(variant, appVersion) && File(dir, path).length() == it.bytes } }
        // the regions detector (bundle 0.7+, group "app:11") when this app has both its files; else the 3-output one
        val det = if (have(REGIONS_META) && have(REGIONS_MODEL)) REGIONS_META else "detector.json"
        return BundleFiles(
            dir, manifest, variant,
            BundleJson.decodeFromString(File(dir, det).readText()),
            BundleJson.decodeFromString(File(dir, "species.json").readText()),
            BundleJson.decodeFromString(File(dir, "head.json").readText()),
            BundleJson.decodeFromString(File(dir, "catalog.json").readText()),
            File(dir, "focus.json").takeIf { it.exists() }?.let { BundleJson.decodeFromString<FocusMeta>(it.readText()) },
            File(dir, "tuning.json").takeIf { it.exists() }?.let { BundleJson.decodeFromString<Tuning>(it.readText()) } ?: Tuning(),
            File(dir, "forage.json").takeIf { it.exists() }?.let { BundleJson.decodeFromString<ForageMeta>(it.readText()) },
        )
    }

    /** A small JSON file; the error body of a non-200 answer is read and closed (0.7.2 left the connection open). */
    private fun text(url: String): String {
        val c = HttpFetch.open(url)
        if (c.responseCode != 200) { val code = c.responseCode; HttpFetch.discard(c); throw IOException("HTTP $code for $url") }
        return c.inputStream.use { it.readBytes().decodeToString() }
    }

    /** The server's current bundle (latest.json). Blocking. */
    fun remoteLatest(server: String): Latest {
        val base = if (server.endsWith("/")) server else "$server/"
        return BundleJson.decodeFromString<Latest>(text(base + "latest.json"))
    }

    fun remoteVersion(server: String): String = remoteLatest(server).version

    /** True when the installed bundle has "app:<N>" files this app can use but has not fetched (the app was
     *  updated after the bundle was downloaded). Downloading the same version again fetches only those. */
    fun missingExtras(): Boolean {
        val (v, variant) = installed() ?: return false
        val dir = File(root, v)
        val manifest = File(dir, "manifest.json").takeIf { it.exists() }?.let { BundleJson.decodeFromString<Manifest>(it.readText()) } ?: return false
        return manifest.files.any { it.wantedFor(variant, appVersion) && !it.wantedFor(variant, 0) && File(dir, it.path).length() != it.bytes }
    }

    /**
     * Any file the installed manifest lists but [dir] lacks is taken from another version directory under the root
     * when its size and SHA-256 match the installed manifest. That is where a killed update leaves them: since D-051
     * only a kill during the commit (the renames at the end of download()), and with 0.7.2 and earlier a kill at
     * any point of the update, which moved the unchanged files first. Returns how many files were moved back.
     */
    fun repairInstalled(dir: File, manifest: Manifest, variant: String): Int {
        val lacking = manifest.files.filter { it.wantedFor(variant, appVersion) && File(dir, it.path).length() != it.bytes }
        if (lacking.isEmpty()) return 0
        val others = root.listFiles()?.filter { it.isDirectory && it != dir }.orEmpty()
        var n = 0
        for (f in lacking) {
            val src = others.map { File(it, f.path) }.firstOrNull { it.length() == f.bytes && sha256(it) == f.sha256 } ?: continue
            val dst = File(dir, f.path)
            dst.parentFile?.mkdirs()
            if (dst.exists()) dst.delete()
            if (src.renameTo(dst)) n++
        }
        return n
    }

    /**
     * Blocking; call off the main thread. [choose] picks the variant from the server's species.json (or
     * returns a fixed one). Fails early, before any large file, when the phone lacks the storage. [cancel] is
     * polled between reads: a cancelled download throws [DownloadCancelled] and keeps its .part files for a resume.
     */
    fun download(server: String, choose: (SpeciesModels) -> String, appVersion: Long = this.appVersion,
                 cancel: () -> Boolean = { false }, onProgress: (Progress) -> Unit): Pair<String, String> {
        // one download at a time in the whole process, and never beside load()'s repair
        if (!LOCK.tryLock(30, TimeUnit.SECONDS)) throw IOException("a model download is already running; wait for it to finish")
        try {
            return downloadLocked(server, choose, appVersion, cancel, onProgress)
        } finally {
            LOCK.unlock()
        }
    }

    private fun downloadLocked(server: String, choose: (SpeciesModels) -> String, appVersion: Long,
                               cancel: () -> Boolean, onProgress: (Progress) -> Unit): Pair<String, String> {
        val base = if (server.endsWith("/")) server else "$server/"
        if (cancel()) throw DownloadCancelled()
        val latest = BundleJson.decodeFromString<Latest>(text(base + "latest.json"))
        if (latest.minApp > appVersion)
            throw IOException("model bundle ${latest.version} needs a newer app: update the app first (Settings → Updates)")
        val manifestText = text(base + latest.manifest)
        val manifest = BundleJson.decodeFromString<Manifest>(manifestText)
        val vbase = base + manifest.version + "/"
        val models = BundleJson.decodeFromString<SpeciesModels>(text(vbase + "species.json"))
        val variant = choose(models)
        require(models[variant] != null) { "variant $variant is not in this bundle" }
        val dir = File(root, manifest.version).apply { mkdirs() }
        val wanted = manifest.files.filter { it.wantedFor(variant, appVersion) }
        val total = wanted.sumOf { it.bytes }
        // A new bundle version: unchanged files (same path, size and hash) are taken from the installed version, but
        // only at the commit below. Until then the installed bundle stays complete, so a ViewModel created during the
        // download (the app reopened while DownloadService runs) still loads it. 0.7.2 moved them first (D-050).
        val prevDir = installed()?.first?.takeIf { it != manifest.version }?.let { File(root, it) }
        val oldHash = prevDir?.let { File(it, "manifest.json") }?.takeIf { it.exists() }
            ?.let { BundleJson.decodeFromString<Manifest>(it.readText()).files.associate { f -> f.path to f.sha256 } }.orEmpty()
        val reuse = wanted.filter { f -> prevDir != null && oldHash[f.path] == f.sha256 && !File(dir, f.path).exists() &&
            File(prevDir, f.path).length() == f.bytes }.toSet()
        val missing = wanted.filter { it !in reuse && File(dir, it.path).length() != it.bytes }
            .sumOf { it.bytes - File(dir, it.path + ".part").length().coerceIn(0, it.bytes) }
        if (root.usableSpace < missing + 200L * 1024 * 1024)
            throw IOException("not enough storage: need %.0f MB free, have %.0f MB".format(missing / 1048576.0 + 200, root.usableSpace / 1048576.0))

        // progress from several workers: one counter, and reports that never go backwards
        val done = AtomicLong(0)
        val reported = AtomicLong(-1)
        val reportLock = Any()
        fun progress(file: String, n: Long, force: Boolean = false) {
            val d = done.addAndGet(n)
            if (!force && d - reported.get() <= (1 shl 20)) return
            synchronized(reportLock) {
                val now = done.get().coerceIn(0, total)
                if (now > reported.get()) { reported.set(now); onProgress(Progress(now, total, file, variant)) }
            }
        }
        val stop = AtomicBoolean(false)
        val stopped = { stop.get() || cancel() }
        val verified = java.util.Collections.synchronizedList(mutableListOf<ManifestFile>())
        // Small files (thumbnails: 4,190 of 4,201 in bundle 0.8) are latency-bound, one request each: fetch several
        // at once. The largest go first, so the species model streams while the thumbnails come in beside it.
        val order = wanted.sortedByDescending { it.bytes }
        val pool = Executors.newFixedThreadPool(PARALLEL.coerceAtMost(order.size.coerceAtLeast(1)))
        val cause = AtomicReference<Throwable?>(null)         // the first real failure, not the stops it caused
        try {
            val jobs = order.map { f -> pool.submit<Unit> {
                if (stopped()) throw DownloadCancelled()
                try {
                    if (f in reuse && sha256(File(prevDir!!, f.path)) == f.sha256) {   // hashed in place, moved at the commit
                        verified += f; progress(f.path, f.bytes, force = true)
                    } else {
                        fetchFile(vbase + f.path, f, dir, stopped) { n -> progress(f.path, n) }
                        progress(f.path, 0, force = true)
                    }
                } catch (e: Throwable) {
                    if (e !is DownloadCancelled) cause.compareAndSet(null, e)
                    stop.set(true)
                    throw e
                }
            } }
            var any: Throwable? = null
            for (j in jobs) try { j.get() } catch (e: ExecutionException) { if (any == null) any = e.cause ?: e }
            if (any != null) throw cause.get() ?: any
        } finally {
            pool.shutdownNow()
        }
        // commit: move the unchanged files over, then name the new version in current.txt. A kill in between leaves the
        // installed bundle incomplete; load() repairs that (repairInstalled). A failed rename moves them back now.
        val moved = mutableListOf<Pair<File, File>>()
        try {
            for (f in verified) {
                val src = File(prevDir!!, f.path)
                val dst = File(dir, f.path)
                dst.parentFile?.mkdirs()
                if (!dst.exists()) { if (!src.renameTo(dst)) throw IOException("could not move ${f.path} into place"); moved += src to dst }
            }
            File(dir, "manifest.json").writeText(manifestText)
        } catch (e: Throwable) {
            for ((src, dst) in moved) if (!src.exists() && dst.exists()) { src.parentFile?.mkdirs(); dst.renameTo(src) }
            throw e
        }
        // other variants' model files are not needed on this phone
        manifest.files.filter { !it.wantedFor(variant, appVersion) }.forEach { File(dir, it.path).delete() }
        val tmp = File(root, "current.txt.tmp")
        tmp.writeText("${manifest.version} $variant")
        if (!tmp.renameTo(current)) { current.writeText("${manifest.version} $variant"); tmp.delete() }
        root.listFiles()?.filter { it.isDirectory && it.name != manifest.version }?.forEach { it.deleteRecursively() }
        return manifest.version to variant
    }

    /** One file into [dir]: kept when already complete, else fetched (resumed from its .part) and renamed into place. */
    private fun fetchFile(url: String, f: ManifestFile, dir: File, stopped: () -> Boolean, onBytes: (Long) -> Unit) {
        val dst = File(dir, f.path)
        if (dst.length() == f.bytes && sha256(dst) == f.sha256) { onBytes(f.bytes); return }
        val part = File(dst.path + ".part")
        HttpFetch.fetch(url, part, f.bytes, f.sha256, stopped, onBytes)
        if (dst.exists()) dst.delete()
        if (!part.renameTo(dst)) throw IOException("could not move ${f.path} into place")
    }

    private fun sha256(f: File): String = HttpFetch.sha256(f)

    companion object {
        /** Serialises download() and load()'s repair across every repository instance in the process. */
        private val LOCK = java.util.concurrent.locks.ReentrantLock()

        /** Files fetched at once. Each thumbnail costs about 128 ms over the tailnet and 26 ms on the LAN (server log,
         *  2026-11-24/26); a scratch test at 30 ms a request went from 13.7 to 77.8 files/s with 6 (D-051). */
        const val PARALLEL = 6

        /** Sidecar of the detector with region outputs (bundle.py --detector-regions). */
        const val REGIONS_META = "detector_rg.json"
        const val REGIONS_MODEL = "detector_rg.tflite"
    }
}
