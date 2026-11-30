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
import io.github.cyberneticmedic.transferner.data.DownloadCancelled
import io.github.cyberneticmedic.transferner.data.HttpFetch
import kotlinx.serialization.encodeToString
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Collections

/**
 * D-051: a partly fetched file is resumed with an HTTP Range request. The server is the JDK's HttpServer, like
 * BundleRepairTest's; [Mode] picks how it answers a Range request.
 */
class ResumeTest {
    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    private val ti = TensorInfo("x", "float32", listOf(1, 3, 224, 224))
    private val species = SpeciesModels(listOf(SpeciesModelMeta("cpu", "CPU", "species_cpu.tflite", "cpu", "CPU", signature = "s",
        input = ti, output = ti, preprocess = SpeciesPreprocess(listOf(0f, 0f, 0f), listOf(1f, 1f, 1f)))))
    private val model = ByteArray(3_000_000) { ((it * 2654435761L) shr 13).toByte() }
    private val manifest = Manifest("0.9", files = listOf(ManifestFile("species_cpu.tflite", model.size.toLong(), sha(model), "species:cpu")))
    private val served = mapOf(
        "/latest.json" to BundleJson.encodeToString(Latest("0.9", "0.9/manifest.json")).toByteArray(),
        "/0.9/manifest.json" to BundleJson.encodeToString(manifest).toByteArray(),
        "/0.9/species.json" to BundleJson.encodeToString(species).toByteArray(),
        "/0.9/species_cpu.tflite" to model,
    )

    /** RANGES honours "bytes=N-"; IGNORE answers 200 with the whole file (the bundle server before D-051);
     *  REFUSE answers 416; WRONG answers 206 from byte 0 whatever was asked. */
    enum class Mode { RANGES, IGNORE, REFUSE, WRONG }

    /** A request: path, Range header, response code, body bytes sent. */
    data class Req(val path: String, val range: String?, val code: Int, val sent: Int)

    private fun serve(mode: Mode, log: MutableList<Req>, slowAfter: Int = Int.MAX_VALUE): HttpServer =
        HttpServer.create(InetSocketAddress("127.0.0.1", 0), 16).apply {
            createContext("/") { ex ->
                val body = served[ex.requestURI.path]
                val range = ex.requestHeaders.getFirst("Range")
                val start = range?.let { Regex("bytes=(\\d+)-").matchEntire(it)?.groupValues?.get(1)?.toInt() }
                fun send(code: Int, from: Int) {
                    val n = body!!.size - from
                    if (code == 206) ex.responseHeaders.add("Content-Range", "bytes $from-${body.size - 1}/${body.size}")
                    ex.sendResponseHeaders(code, n.toLong())
                    log += Req(ex.requestURI.path, range, code, n)
                    runCatching {
                        ex.responseBody.use { out ->
                            var off = from
                            while (off < body.size) {                 // in chunks, slowly past [slowAfter], so a cancel can land
                                val k = minOf(65536, body.size - off)
                                out.write(body, off, k); off += k
                                if (off > slowAfter) Thread.sleep(20)
                            }
                        }
                    }
                }
                when {
                    body == null -> { ex.sendResponseHeaders(404, -1); log += Req(ex.requestURI.path, range, 404, 0) }
                    start == null -> send(200, 0)
                    mode == Mode.RANGES && start < body.size -> send(206, start)
                    mode == Mode.REFUSE -> { ex.responseHeaders.add("Content-Range", "bytes */${body.size}"); ex.sendResponseHeaders(416, -1)
                        log += Req(ex.requestURI.path, range, 416, 0) }
                    mode == Mode.WRONG -> send(206, 0)
                    else -> send(200, 0)
                }
                ex.close()
            }
            start()
        }

    private fun withPart(root: File, prefix: ByteArray) {
        File(root, "0.9").mkdirs()
        File(root, "0.9/species_cpu.tflite.part").writeBytes(prefix)
    }

    private fun url(s: HttpServer) = "http://127.0.0.1:${s.address.port}/"
    private fun modelRequests(log: List<Req>) = log.filter { it.path == "/0.9/species_cpu.tflite" }

    @Test
    fun resumesInsideTheFileWhenTheServerHonoursRange() {
        val root = Files.createTempDirectory("resume").toFile()
        val log = Collections.synchronizedList(mutableListOf<Req>())
        val server = serve(Mode.RANGES, log)
        try {
            withPart(root, model.copyOf(1_800_000))                     // what an interrupted run leaves
            val seen = mutableListOf<Long>()
            BundleRepository(root).download(url(server), { "cpu" }) { seen += it.doneBytes }
            val req = modelRequests(log).single()
            println("RESUME: ${req.range} -> ${req.code}, ${req.sent} of ${model.size} bytes sent")
            assertEquals("bytes=1800000-", req.range)
            assertEquals(206, req.code)
            assertEquals(model.size - 1_800_000, req.sent)
            assertTrue(File(root, "0.9/species_cpu.tflite").readBytes().contentEquals(model))
            assertFalse(File(root, "0.9/species_cpu.tflite.part").exists())
            assertEquals(model.size.toLong(), seen.last())               // the kept prefix counts towards the progress
        } finally { server.stop(0); root.deleteRecursively() }
    }

    @Test
    fun aServerThatAnswers200ToARangeRequestCostsOneFullFetch() {
        val root = Files.createTempDirectory("norange").toFile()
        val log = Collections.synchronizedList(mutableListOf<Req>())
        val server = serve(Mode.IGNORE, log)
        try {
            withPart(root, model.copyOf(1_800_000))
            var last = 0L
            BundleRepository(root).download(url(server), { "cpu" }) { assertTrue(it.doneBytes >= last); last = it.doneBytes }
            val req = modelRequests(log).single()
            assertEquals("bytes=1800000-", req.range)
            assertEquals(200, req.code)
            assertEquals(model.size, req.sent)
            assertTrue(File(root, "0.9/species_cpu.tflite").readBytes().contentEquals(model))
            assertEquals(model.size.toLong(), last)                     // not 1.8 MB too many: the prefix was not counted
        } finally { server.stop(0); root.deleteRecursively() }
    }

    @Test
    fun aBadPrefixIsFetchedWholeInTheSameRun() {
        val root = Files.createTempDirectory("badpart").toFile()
        val log = Collections.synchronizedList(mutableListOf<Req>())
        val server = serve(Mode.RANGES, log)
        try {
            withPart(root, ByteArray(1_000_000) { 7 })                  // wrong bytes: the resumed file fails its SHA-256
            var last = 0L
            BundleRepository(root).download(url(server), { "cpu" }) { assertTrue("progress went back", it.doneBytes >= last); last = it.doneBytes }
            val reqs = modelRequests(log)
            assertEquals(listOf("bytes=1000000-", null), reqs.map { it.range })
            assertEquals(listOf(206, 200), reqs.map { it.code })
            assertTrue(File(root, "0.9/species_cpu.tflite").readBytes().contentEquals(model))
            assertEquals(model.size.toLong(), last)
        } finally { server.stop(0); root.deleteRecursively() }
    }

    @Test
    fun a416OrAWrongRangeStartsTheFileOver() {
        for (mode in listOf(Mode.REFUSE, Mode.WRONG)) {
            val root = Files.createTempDirectory("refuse").toFile()
            val log = Collections.synchronizedList(mutableListOf<Req>())
            val server = serve(mode, log)
            try {
                withPart(root, model.copyOf(1_000_000))
                BundleRepository(root).download(url(server), { "cpu" }) {}
                val reqs = modelRequests(log)
                assertEquals("$mode", listOf("bytes=1000000-", null), reqs.map { it.range })
                assertEquals("$mode", if (mode == Mode.REFUSE) 416 else 206, reqs.first().code)
                assertTrue(File(root, "0.9/species_cpu.tflite").readBytes().contentEquals(model))
            } finally { server.stop(0); root.deleteRecursively() }
        }
    }

    @Test
    fun cancelKeepsThePartAndTheNextRunResumesIt() {
        val root = Files.createTempDirectory("cancel").toFile()
        val log = Collections.synchronizedList(mutableListOf<Req>())
        val server = serve(Mode.RANGES, log, slowAfter = 500_000)
        try {
            val repo = BundleRepository(root)
            val seen = java.util.concurrent.atomic.AtomicLong(0)
            try {
                repo.download(url(server), { "cpu" }, cancel = { seen.get() > 1_000_000 }) { seen.set(it.doneBytes) }
                fail("cancel must stop the download")
            } catch (e: DownloadCancelled) { }
            val kept = File(root, "0.9/species_cpu.tflite.part").length()
            println("CANCEL: .part kept $kept bytes")
            assertTrue(kept in 1 until model.size)
            assertEquals(null, repo.installed())                         // nothing was committed
            repo.download(url(server), { "cpu" }) {}
            val last = modelRequests(log).last()
            assertEquals("bytes=$kept-", last.range)
            assertEquals(model.size - kept.toInt(), last.sent)
            assertTrue(File(root, "0.9/species_cpu.tflite").readBytes().contentEquals(model))
        } finally { server.stop(0); root.deleteRecursively() }
    }

    @Test
    fun aCompletePartLeftBeforeItsRenameIsNotFetchedAgain() {
        val root = Files.createTempDirectory("fullpart").toFile()
        val log = Collections.synchronizedList(mutableListOf<Req>())
        val server = serve(Mode.RANGES, log)
        try {
            withPart(root, model.copyOf())                               // killed between the last write and the rename
            BundleRepository(root).download(url(server), { "cpu" }) {}
            assertTrue(modelRequests(log).isEmpty())
            assertTrue(File(root, "0.9/species_cpu.tflite").readBytes().contentEquals(model))
        } finally { server.stop(0); root.deleteRecursively() }
    }

    @Test
    fun aMissingFileIsAnHttpError() {
        val root = Files.createTempDirectory("missing").toFile()
        val log = Collections.synchronizedList(mutableListOf<Req>())
        val server = serve(Mode.RANGES, log)
        try {
            val part = File(root, "x.part")
            try { HttpFetch.fetch(url(server) + "0.9/nope.bin", part, 10, "00"); fail("404 must throw") }
            catch (e: IOException) { assertTrue(e.message!!, e.message!!.contains("HTTP 404")) }
        } finally { server.stop(0); root.deleteRecursively() }
    }

    @Test
    fun contentRangeMustMatchTheFile() {
        assertTrue(HttpFetch.rangeMatches("bytes 100-999/1000", 100, 1000))
        assertTrue(HttpFetch.rangeMatches("bytes 100-999/*", 100, 1000))
        assertFalse(HttpFetch.rangeMatches("bytes 0-999/1000", 100, 1000))
        assertFalse(HttpFetch.rangeMatches("bytes 100-998/1000", 100, 1000))
        assertFalse(HttpFetch.rangeMatches("bytes 100-999/2000", 100, 1000))
        assertFalse(HttpFetch.rangeMatches(null, 100, 1000))
    }
}
