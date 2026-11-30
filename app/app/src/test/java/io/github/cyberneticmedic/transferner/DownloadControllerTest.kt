package io.github.cyberneticmedic.transferner

import com.sun.net.httpserver.HttpServer
import io.github.cyberneticmedic.transferner.core.BundleJson
import io.github.cyberneticmedic.transferner.core.DeviceInfo
import io.github.cyberneticmedic.transferner.core.Latest
import io.github.cyberneticmedic.transferner.core.Manifest
import io.github.cyberneticmedic.transferner.core.ManifestFile
import io.github.cyberneticmedic.transferner.core.Plan
import io.github.cyberneticmedic.transferner.core.Runtime
import io.github.cyberneticmedic.transferner.core.SpeciesModelMeta
import io.github.cyberneticmedic.transferner.core.SpeciesModels
import io.github.cyberneticmedic.transferner.core.SpeciesPreprocess
import io.github.cyberneticmedic.transferner.core.TensorInfo
import io.github.cyberneticmedic.transferner.data.BundleRepository
import io.github.cyberneticmedic.transferner.data.DownloadController
import io.github.cyberneticmedic.transferner.data.DownloadController.State
import kotlinx.serialization.encodeToString
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Collections

/**
 * D-051: the process-wide download controller that DownloadService runs. Its state machine, without Android: the
 * service's launcher is a lambda here, and the request downloads from a local HttpServer.
 */
class DownloadControllerTest {
    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    private val ti = TensorInfo("x", "float32", listOf(1, 3, 224, 224))
    private fun meta(id: String) = SpeciesModelMeta(id, id, "species_$id.tflite", id, "CPU", signature = "s",
        input = ti, output = ti, preprocess = SpeciesPreprocess(listOf(0f, 0f, 0f), listOf(1f, 1f, 1f)))
    private val species = SpeciesModels(listOf(meta("cpu"), meta("cpu-small")))
    private val model = ByteArray(2_000_000) { (it * 131).toByte() }
    private val manifest = Manifest("0.9", files = listOf(
        ManifestFile("catalog.json", 2, sha("{}".toByteArray())),
        ManifestFile("species_cpu.tflite", model.size.toLong(), sha(model), "species:cpu")))
    private val served = mapOf(
        "/latest.json" to BundleJson.encodeToString(Latest("0.9", "0.9/manifest.json")).toByteArray(),
        "/0.9/manifest.json" to BundleJson.encodeToString(manifest).toByteArray(),
        "/0.9/species.json" to BundleJson.encodeToString(species).toByteArray(),
        "/0.9/catalog.json" to "{}".toByteArray(),
        "/0.9/species_cpu.tflite" to model,
    )

    private fun serve(slow: Boolean = false): HttpServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 16).apply {
        createContext("/") { ex ->
            val body = served[ex.requestURI.path]
            if (body == null) ex.sendResponseHeaders(404, -1) else {
                ex.sendResponseHeaders(200, body.size.toLong())
                runCatching { ex.responseBody.use { out ->
                    var off = 0
                    while (off < body.size) { val k = minOf(65536, body.size - off); out.write(body, off, k); off += k; if (slow) Thread.sleep(15) }
                } }
            }
            ex.close()
        }
        start()
    }

    private fun request(root: File, server: HttpServer?, resolve: ((String) -> String)? = null) = DownloadController.Request(
        root, "http://typed-in/", 13,
        resolve = resolve ?: { "http://127.0.0.1:${server!!.address.port}/" }, choose = { "cpu" })

    @Test
    fun oneDownloadAtATimeEndingInDone() {
        val root = Files.createTempDirectory("ctl").toFile()
        val server = serve()
        try {
            val c = DownloadController()
            var launched = 0
            val req = request(root, server)
            assertNull(c.start(req) { launched++ })
            assertEquals(State.Running(null, null), c.state.value)
            assertTrue(c.running)
            assertNotNull("a second start while one runs is refused", c.start(request(root, server)) { launched++ })
            assertEquals(1, launched)
            assertTrue(c.hasPending())
            val taken = c.take()
            assertTrue(taken === req)
            assertNull("the request is handed out once", c.take())
            val seen = Collections.synchronizedList(mutableListOf<Long>())
            val states = Collections.synchronizedList(mutableListOf<State>())
            c.run(taken!!) { seen += it.doneBytes; states += c.state.value }
            val done = c.state.value as State.Done
            assertEquals("0.9", done.version); assertEquals("cpu", done.variant)
            assertEquals("http://127.0.0.1:${server.address.port}/", done.server)
            assertEquals(1L, done.seq)
            assertEquals(1L, DownloadController.seqOf(done))
            assertTrue(states.all { it is State.Running && it.server == done.server && it.p != null })
            assertEquals(seen.sorted(), seen.toList())
            assertEquals("0.9" to "cpu", BundleRepository(root).installed())
            // the next download gets the next seq, so a ViewModel can tell a new result from one it has handled
            assertNull(c.start(request(root, server)) { })
            c.run(c.take()!!)
            assertEquals(2L, (c.state.value as State.Done).seq)
        } finally { server.stop(0); root.deleteRecursively() }
    }

    @Test
    fun aLauncherThatThrowsLeavesTheControllerStartable() {
        val root = Files.createTempDirectory("ctl-throw").toFile()
        try {
            val c = DownloadController()
            val why = c.start(request(root, null)) { throw IllegalStateException("startForegroundService() not allowed") }
            assertNotNull(why)
            assertTrue(why!!, why.contains("not allowed"))
            val failed = c.state.value as State.Failed
            assertFalse(failed.cancelled)
            assertFalse(c.hasPending())
            assertFalse(c.running)
            assertNull("a later tap starts again", c.start(request(root, null)) { })
            assertTrue(c.running)
        } finally { root.deleteRecursively() }
    }

    @Test
    fun theServiceGivingUpDropsTheRequest() {
        val root = Files.createTempDirectory("ctl-fail").toFile()
        try {
            val c = DownloadController()
            assertNull(c.start(request(root, null)) { })
            c.fail("Android did not let the model download start")
            assertNull(c.take())
            assertEquals("Android did not let the model download start", (c.state.value as State.Failed).message)
            c.fail("again")                                              // not running: no second result
            assertEquals(1L, DownloadController.seqOf(c.state.value))
        } finally { root.deleteRecursively() }
    }

    @Test
    fun noServerAnsweringIsAFailureWithItsReason() {
        val root = Files.createTempDirectory("ctl-noserver").toFile()
        try {
            val c = DownloadController()
            val req = request(root, null) { throw IOException("no bundle server answered (tried http://typed-in/)") }
            assertNull(c.start(req) { })
            c.run(c.take()!!)
            val f = c.state.value as State.Failed
            assertFalse(f.cancelled)
            assertTrue(f.message, f.message.startsWith("no bundle server answered"))
        } finally { root.deleteRecursively() }
    }

    @Test
    fun cancelByTheUserAndStopByTheSystem() {
        for (reason in listOf(null, "Android stopped the model download: its daily time for background transfers is used up.")) {
            val root = Files.createTempDirectory("ctl-cancel").toFile()
            val server = serve(slow = true)
            try {
                val c = DownloadController()
                assertNull(c.start(request(root, server)) { })
                c.run(c.take()!!) { p -> if (p.doneBytes > 500_000) c.cancel(reason) }
                val f = c.state.value as State.Failed
                if (reason == null) {
                    assertTrue(f.cancelled); assertEquals("Model download cancelled.", f.message)
                } else {
                    assertFalse("a system stop is shown as a failure", f.cancelled); assertEquals(reason, f.message)
                }
                assertTrue(File(root, "0.9/species_cpu.tflite.part").length() > 0)
                assertNull(BundleRepository(root).installed())
                // a new start clears the cancel: this one runs to the end
                assertNull(c.start(request(root, server)) { })
                c.run(c.take()!!)
                assertTrue(c.state.value is State.Done)
            } finally { server.stop(0); root.deleteRecursively() }
        }
    }

    @Test
    fun aCancelBeforeTheServiceTakesTheRequestEndsItAtOnce() {
        val root = Files.createTempDirectory("ctl-early").toFile()
        try {
            val c = DownloadController()
            var resolved = false
            assertNull(c.start(request(root, null) { resolved = true; "http://127.0.0.1:1/" }) { })
            c.cancel()
            c.run(c.take()!!)
            assertTrue((c.state.value as State.Failed).cancelled)
            assertFalse("no server probe after a cancel", resolved)
        } finally { root.deleteRecursively() }
    }

    @Test
    fun theDownloadKeepsAStoredPlanAndPlansAFreshOneOtherwise() {
        val moto = DeviceInfo("motorola", "moto g power - 2025", "Mediatek", "MT6835", 8f, 8, 36, true)
        val stored = Plan("cpu-small", Runtime.CPU, 2, 2, 6, "chosen in Settings")
        var reads = 0
        val profile = { reads++; moto }
        assertEquals(stored, DownloadController.planFor(stored, species, profile))
        assertEquals("a stored plan that fits does not read (probe) the profile", 0, reads)
        val gone = Plan("gpu", Runtime.GPU, 4, 2, 15, "flagship")              // not on this server
        assertEquals("cpu", DownloadController.planFor(gone, species, profile).speciesVariant)
        assertEquals("cpu", DownloadController.planFor(null, species, profile).speciesVariant)
        assertEquals(2, reads)
    }

    @Test
    fun theFirstStopOfADownloadKeepsItsReason() {
        val timeout = "Android stopped the model download: its daily time for background transfers is used up."
        val destroyed = "The model download service was stopped. Tap Download to resume."
        // onTimeout, then onDestroy while the job unwinds: the timeout's reason is shown; a user Cancel, then a
        // system stop: still a cancel (no error shown); a system stop, then a Cancel tap: still the system's reason
        for ((first, second) in listOf(timeout to destroyed, null to destroyed, destroyed to null)) {
            val root = Files.createTempDirectory("ctl-first").toFile()
            val server = serve(slow = true)
            try {
                val c = DownloadController()
                assertNull(c.start(request(root, server)) { })
                c.run(c.take()!!) { p -> if (p.doneBytes > 500_000) { c.cancel(first); c.cancel(second) } }
                val f = c.state.value as State.Failed
                if (first == null) {
                    assertTrue(f.cancelled); assertEquals("Model download cancelled.", f.message)
                } else {
                    assertFalse(f.cancelled); assertEquals(first, f.message)
                }
                // start() clears it: the next download's stop reports its own reason
                assertNull(c.start(request(root, server)) { })
                c.run(c.take()!!) { c.cancel(destroyed) }                    // at its first report (every 1 MiB)
                val g = c.state.value as State.Failed
                assertFalse(g.cancelled); assertEquals(destroyed, g.message)
            } finally { server.stop(0); root.deleteRecursively() }
        }
    }
}
