package io.github.cyberneticmedic.transferner

import io.github.cyberneticmedic.transferner.core.SpeciesRunner
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * D-051: the species thread's generation gate and slot (core/SpeciesRunner, the code AppViewModel runs), forced
 * through the interleavings D-050 left open. Models are stand-ins named "<bundle>@<threads>"; the context is the
 * bundle name, as the ViewModel's context is the bundle files plus their capture rules.
 */
class SpeciesRunnerTest {
    class Model(val name: String) : AutoCloseable {
        @Volatile var closed = false
        override fun close() { closed = true }
    }

    private val exec = Executors.newSingleThreadExecutor()
    private val opened = Collections.synchronizedList(mutableListOf<Model>())
    private val retried = Collections.synchronizedList(mutableListOf<String>())

    @After fun stop() { exec.shutdownNow() }

    /** The plan is a thread count; a failure retries with 2 threads (DevicePlanner.fallback's same-variant step). */
    private fun runner(open: (String, Int) -> Model) = SpeciesRunner<Model, String, Int>(exec,
        open = { c, p -> open(c, p).also { opened += it } },
        retryPlan = { c, p, _ -> retried += "$c@$p"; if (p > 2) 2 else null })

    private fun <T> block(b: suspend () -> T): T = runBlocking { withTimeout(5_000) { b() } }
    private fun current(r: SpeciesRunner<Model, String, Int>) = block { r.use { s -> s?.let { it.model.name to it.context } } }

    @Test fun aStaleRetryNeverReplacesTheNewerModelNorStepsThePlanDown() {
        for (aGone in listOf(false, true)) {                            // A's directory kept, or deleted by B's commit
            retried.clear(); opened.clear()
            val started = CountDownLatch(1); val release = CountDownLatch(1)
            val r = runner { c, p ->
                if (c == "A" && p == 4) { started.countDown(); release.await(5, TimeUnit.SECONDS); throw RuntimeException("XNNPack: out of memory") }
                if (c == "A" && aGone) throw RuntimeException("species_cpu.tflite: no such file")
                Model("$c@$p")
            }
            r.load("A", 4); assertTrue(started.await(5, TimeUnit.SECONDS))
            r.load("B", 4)                                              // a download finished while A was loading
            release.countDown()
            assertTrue(block { r.await() })
            assertEquals("B@4" to "B", current(r))
            assertTrue("A's failure is stale: no retry, no plan step-down", retried.isEmpty())
            assertTrue(r.ready)
        }
    }

    @Test fun aFailedNewerLoadReportsFalseAndTheStaleModelIsClosed() {
        val started = CountDownLatch(1); val release = CountDownLatch(1)
        val r = runner { c, p ->
            if (c == "A") { started.countDown(); release.await(5, TimeUnit.SECONDS); Model("A@$p") }
            else throw RuntimeException("B is broken")
        }
        r.load("A", 2); assertTrue(started.await(5, TimeUnit.SECONDS))
        r.load("B", 2)
        release.countDown()
        assertFalse("0.7.2 reported A's success for B", block { r.await() })
        assertNull(current(r))
        assertTrue("A loaded after it was superseded, so it is closed", opened.single { it.name == "A@2" }.closed)
        assertFalse(r.ready)
        assertEquals(listOf("B@2"), retried.toList())
    }

    @Test fun aRetryOnTheSameFilesIsTheLoadsResult() {
        val r = runner { c, p -> if (p == 4) throw RuntimeException("out of memory") else Model("$c@$p") }
        r.load("A", 4)
        assertTrue(block { r.await() })
        assertEquals("A@2" to "A", current(r))
        assertEquals(listOf("A@4"), retried.toList())
    }

    @Test fun anIdentificationKeepsTheModelAndContextItStartedWith() {
        val r = runner { c, p -> Model("$c@$p") }
        r.load("A", 4)
        assertTrue(block { r.await() })
        val inside = CountDownLatch(1); val release = CountDownLatch(1)
        val result = runBlocking {
            val run = async(Dispatchers.Default) {
                r.use { s ->
                    val sl = s!!
                    inside.countDown(); release.await(5, TimeUnit.SECONDS)
                    Triple(sl.model.name, sl.context, sl.model.closed)      // what identify() reads after the model ran
                }
            }
            assertTrue(inside.await(5, TimeUnit.SECONDS))
            r.load("B", 4)                                              // loadModels(B) mid-identification
            release.countDown()
            withTimeout(5_000) { run.await() }
        }
        assertEquals(Triple("A@4", "A", false), result)
        assertTrue(block { r.await() })
        assertEquals("B@4" to "B", current(r))
        assertTrue("A is closed before B is opened (one model in memory)", opened.single { it.name == "A@4" }.closed)
    }

    @Test fun aRefusedTaskOrAThrowingRetryStillResolvesTheGeneration() {
        val r1 = runner { _, _ -> throw RuntimeException("never") }
        exec.shutdown()                                                  // the ViewModel was cleared
        r1.load("A", 4)
        assertFalse(block { r1.await() })

        val exec2 = Executors.newSingleThreadExecutor()
        try {
            val r2 = SpeciesRunner<Model, String, Int>(exec2,
                open = { _, _ -> throw RuntimeException("load failed") },
                retryPlan = { _, _, _ -> throw IllegalStateException("fallback threw") })
            r2.load("A", 4)
            assertFalse("0.7.2 would wait for ever", block { r2.await() })
        } finally { exec2.shutdownNow() }
    }

    @Test fun readyOnlyForTheCurrentGeneration() {
        val release = CountDownLatch(1)
        val r = runner { c, p -> if (c == "B") release.await(5, TimeUnit.SECONDS); Model("$c@$p") }
        assertFalse(r.ready)
        r.load("A", 4)
        assertTrue(block { r.await() }); assertTrue(r.ready)
        r.load("B", 4)
        assertFalse("A's result does not count for B", r.ready)
        release.countDown()
        assertTrue(block { r.await() }); assertTrue(r.ready)
        r.close()
        assertFalse(r.ready)
    }
}
