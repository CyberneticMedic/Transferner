package io.github.cyberneticmedic.transferner

import com.sun.net.httpserver.HttpServer
import io.github.cyberneticmedic.transferner.core.BundleJson
import io.github.cyberneticmedic.transferner.core.Latest
import io.github.cyberneticmedic.transferner.core.Manifest
import io.github.cyberneticmedic.transferner.core.ManifestFile
import io.github.cyberneticmedic.transferner.core.SpeciesModelMeta
import io.github.cyberneticmedic.transferner.core.SpeciesModels
import io.github.cyberneticmedic.transferner.core.SpeciesPreprocess
import io.github.cyberneticmedic.transferner.core.TensorInfo
import io.github.cyberneticmedic.transferner.data.BundleRepository
import kotlinx.serialization.encodeToString
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.InetSocketAddress
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Collections
import java.util.concurrent.Executors

/**
 * D-051 update behaviour of BundleRepository.download:
 *  - the installed bundle stays complete while an update to a new version runs (0.7.2 moved its unchanged files out
 *    first, so a ViewModel created mid-download found no models);
 *  - many small files on a latency-bound path (the tailnet) are fetched several at a time, with progress that never
 *    goes backwards.
 */
class UpdateBehaviourTest {
    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    private fun mf(path: String, b: ByteArray, group: String? = null) = ManifestFile(path, b.size.toLong(), sha(b), group)
    private val ti = TensorInfo("x", "float32", listOf(1, 3, 224, 224))
    private val species = SpeciesModels(listOf(SpeciesModelMeta("cpu", "CPU", "species_cpu.tflite", "cpu", "CPU", signature = "s",
        input = ti, output = ti, preprocess = SpeciesPreprocess(listOf(0f, 0f, 0f), listOf(1f, 1f, 1f)))))

    private fun serve(files: Map<String, ByteArray>, delayMs: Long = 0, onRequest: (String) -> Unit = {}): HttpServer =
        HttpServer.create(InetSocketAddress("127.0.0.1", 0), 64).apply {
            executor = Executors.newFixedThreadPool(16)
            createContext("/") { ex ->
                val path = ex.requestURI.path
                onRequest(path)
                if (delayMs > 0) Thread.sleep(delayMs)
                val body = files[path]
                if (body == null) ex.sendResponseHeaders(404, -1) else { ex.sendResponseHeaders(200, body.size.toLong()); ex.responseBody.use { it.write(body) } }
                ex.close()
            }
            start()
        }

    private fun install(root: File, version: String, files: Map<String, ByteArray>, groups: Map<String, String> = emptyMap()): Manifest {
        val m = Manifest(version, files = files.map { (p, b) -> mf(p, b, groups[p]) })
        val dir = File(root, version)
        for ((p, b) in files) File(dir, p).apply { parentFile.mkdirs(); writeBytes(b) }
        File(dir, "manifest.json").writeText(BundleJson.encodeToString(m))
        File(dir, "species.json").writeText(BundleJson.encodeToString(species))
        File(root, "current.txt").writeText("$version cpu")
        return m
    }

    @Test
    fun installedBundleStaysCompleteDuringAnUpdateAndUnchangedFilesAreMovedNotFetched() {
        val root = Files.createTempDirectory("during").toFile()
        val model = ByteArray(8192) { (it * 7).toByte() }
        val oldFiles = linkedMapOf("catalog.json" to "{}".toByteArray(), "species_cpu.tflite" to model, "tuning.json" to "old".toByteArray())
        install(root, "0.8", oldFiles, mapOf("species_cpu.tflite" to "species:cpu"))
        val newFiles = linkedMapOf("catalog.json" to "{}".toByteArray(), "species_cpu.tflite" to model, "tuning.json" to "new".toByteArray())
        val m = Manifest("0.9", files = newFiles.map { (p, b) -> mf(p, b, if (p == "species_cpu.tflite") "species:cpu" else null) })
        val served = mutableMapOf(
            "/latest.json" to BundleJson.encodeToString(Latest("0.9", "0.9/manifest.json")).toByteArray(),
            "/0.9/manifest.json" to BundleJson.encodeToString(m).toByteArray(),
            "/0.9/species.json" to BundleJson.encodeToString(species).toByteArray(),
        )
        for ((p, b) in newFiles) served["/0.9/$p"] = b
        // while the changed file is being served, look at the installed version from another thread (the server's):
        // are all of its files still where its manifest says?
        var completeDuring: Boolean? = null
        val requested = Collections.synchronizedList(mutableListOf<String>())
        val server = serve(served) { path ->
            requested += path
            if (path == "/0.9/tuning.json")
                completeDuring = oldFiles.all { (p, b) -> File(root, "0.8/$p").length() == b.size.toLong() }
        }
        try {
            val ino = { f: File -> Files.getAttribute(f.toPath(), "unix:ino") }
            val before = ino(File(root, "0.8/species_cpu.tflite"))
            BundleRepository(root).download("http://127.0.0.1:${server.address.port}/", { "cpu" }) {}
            println("installed 0.8 complete while 0.9 downloads: $completeDuring")
            assertEquals("0.9" to "cpu", BundleRepository(root).installed())
            assertTrue(File(root, "0.9/species_cpu.tflite").readBytes().contentEquals(model))
            assertEquals("the installed bundle must stay complete during the download", true, completeDuring)
            assertEquals("the unchanged model is moved at the commit, not fetched", before, ino(File(root, "0.9/species_cpu.tflite")))
            assertFalse("/0.9/species_cpu.tflite" in requested)
            assertFalse(File(root, "0.8").exists())
        } finally {
            server.stop(0); root.deleteRecursively()
        }
    }

    @Test
    fun manySmallFilesOnALatencyBoundPathAreFetchedInParallel() {
        val root = Files.createTempDirectory("small").toFile()
        val n = 200
        val delayMs = 30L
        val thumbs = (0 until n).associate { "thumbs/$it.jpg" to ByteArray(28_000) { b -> (b * 31 + it).toByte() } }
        val m = Manifest("0.9", files = thumbs.map { (p, b) -> mf(p, b) } + mf("species_cpu.tflite", ByteArray(10), "species:cpu"))
        val served = mutableMapOf(
            "/latest.json" to BundleJson.encodeToString(Latest("0.9", "0.9/manifest.json")).toByteArray(),
            "/0.9/manifest.json" to BundleJson.encodeToString(m).toByteArray(),
            "/0.9/species.json" to BundleJson.encodeToString(species).toByteArray(),
            "/0.9/species_cpu.tflite" to ByteArray(10),
        )
        for ((p, b) in thumbs) served["/0.9/$p"] = b
        val server = serve(served, delayMs)
        try {
            val seen = Collections.synchronizedList(mutableListOf<Long>())
            val t0 = System.nanoTime()
            BundleRepository(root).download("http://127.0.0.1:${server.address.port}/", { "cpu" }) { seen += it.doneBytes }
            val s = (System.nanoTime() - t0) / 1e9
            println("SMALL-FILES: $n files x $delayMs ms per request: %.2f s (%.1f files/s)".format(s, n / s))
            assertEquals("0.9" to "cpu", BundleRepository(root).installed())
            // one at a time this takes at least n x 30 ms = 6 s
            assertTrue("%.2f s".format(s), s < 4.0)
            assertEquals("progress must never go backwards", seen.sorted(), seen.toList())
            assertEquals(m.files.sumOf { it.bytes }, seen.last())
        } finally {
            server.stop(0); root.deleteRecursively()
        }
    }
}
