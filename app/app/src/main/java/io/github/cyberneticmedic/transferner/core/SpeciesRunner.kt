package io.github.cyberneticmedic.transferner.core

import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext
import java.util.concurrent.ExecutorService
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicInteger

/**
 * The species thread (D-051): one model at a time, loaded and run on [executor], with the bundle snapshot it was
 * loaded from. Fixes the two races D-050 left open:
 *
 *  1. Every [load] starts a generation. A load, or its retry with fewer threads, that belongs to an older generation
 *     does nothing: it never closes or replaces the newer model, never steps the plan down ([retryPlan] is only
 *     asked for the current generation) and never reports the newer generation's result. The current generation is
 *     always resolved (false in a finally, and when the executor refuses the task), so [await] cannot hang on it.
 *     0.7.2 shared one CompletableDeferred across loads: a stale retry could close the new model while the token read
 *     true, and identify() then hit `identifier!!`.
 *  2. The model and its [Slot.context] (the bundle files and the capture rules built from them) are set together on
 *     the species thread and read once at the start of a [use] block, so an identification never analyses one
 *     bundle's probabilities with another bundle's catalog, traits or tuning. 0.7.2 read the rules after the model
 *     ran, while a finished download could replace them on the main thread.
 *
 * Plain Kotlin and generic, so the real code is unit-tested (SpeciesRunnerTest) with stand-in models.
 */
class SpeciesRunner<M : AutoCloseable, C, P>(
    private val executor: ExecutorService,
    /** On the species thread: open the model for [C] with plan [P], or throw. */
    private val open: (C, P) -> M,
    /** On the species thread, current generation only: the plan to retry the same files with, or null to give up. */
    private val retryPlan: (C, P, Throwable) -> P?,
    /** On the species thread, after the slot is set: status messages. Its exceptions are ignored. */
    private val onOpened: (C, P, M) -> Unit = { _, _, _ -> },
) {
    class Slot<M, C>(val model: M, val context: C)
    /** The latest generation and its result: null while it loads. */
    data class Status(val gen: Int, val ok: Boolean?)

    private val gen = AtomicInteger()
    private val _status = MutableStateFlow(Status(0, null))
    val status: StateFlow<Status> = _status
    @Volatile private var slot: Slot<M, C>? = null
    private val dispatcher = executor.asCoroutineDispatcher()

    /** The current generation loaded (walk alerts check this before asking for a confirmation). */
    val ready: Boolean get() = _status.value.let { it.gen == gen.get() && it.ok == true }

    /** Starts a new generation (main thread). The previous model is closed on the species thread first. */
    fun load(context: C, plan: P): Int {
        val g = gen.incrementAndGet()
        _status.value = Status(g, null)
        submit(g) { attempt(context, plan, g) }
        return g
    }

    /** The current generation's result: true once its model is loaded, false if it could not be. */
    suspend fun await(): Boolean = _status.first { it.gen == gen.get() && it.ok != null }.ok!!

    /** Runs [block] on the species thread with the slot as it is now (null when no model is loaded). */
    suspend fun <T> use(block: (Slot<M, C>?) -> T): T = withContext(dispatcher) { block(slot) }

    /** Closes the model (ViewModel cleared); later loads of this generation are stale. */
    fun close() {
        gen.incrementAndGet()
        runCatching { executor.execute { slot?.model?.let { runCatching { it.close() } }; slot = null } }
    }

    private fun resolve(g: Int, ok: Boolean) { _status.compareAndSet(Status(g, null), Status(g, ok)) }

    private fun submit(g: Int, task: () -> Unit) {
        try {
            executor.execute(task)
        } catch (e: RejectedExecutionException) {             // shut down (the ViewModel was cleared)
            resolve(g, false)
        }
    }

    private fun stale(g: Int) = g != gen.get()

    private fun attempt(context: C, plan: P, g: Int) {
        if (stale(g)) return                                    // a newer load is queued behind this one
        var handedOn = false
        try {
            slot?.let { s -> slot = null; runCatching { s.model.close() } }   // one model in memory at a time
            val m = open(context, plan)
            if (stale(g)) { runCatching { m.close() }; return }  // superseded while loading
            slot = Slot(m, context)
            runCatching { onOpened(context, plan, m) }
            resolve(g, true)
        } catch (e: Throwable) {
            if (stale(g)) return                                // no stale retry, plan step-down or Setup prompt
            val next = retryPlan(context, plan, e)              // may throw: the finally resolves false
            if (next != null) {
                handedOn = true
                submit(g) { attempt(context, next, g) }
            }
        } finally {
            if (!handedOn) resolve(g, false)                    // no-op once resolved, or for a stale generation
        }
    }
}

/**
 * Two photos of one plant are fused only over the same species list (D-051): another bundle version can have
 * another catalog (0.6.1 -> 0.7: 4,411 -> 4,531 species), and index-wise fusion would mix species. Versions with
 * the same names in the same order (0.7 -> 0.8) still fuse.
 */
fun sameSpeciesList(a: Catalog, b: Catalog): Boolean =
    a === b || (a.species.size == b.species.size && a.species.indices.all { a.species[it].name == b.species[it].name })

/**
 * The first photo's caution banner carried onto a second photo identified with another species list (D-038: false
 * positives over false negatives; a warning already shown is never dropped). Rows are moved to the species of the
 * same name in [catalog]; a species the new list lacks loses its row but the banner itself stays on.
 */
fun carryCaution(first: Caution, catalog: Catalog, summary: (Int) -> TraitSummary): Caution {
    if (!first.show) return first.copy(inTop = emptyList(), also = emptyList())
    val byName = HashMap<String, Species>()
    for (s in catalog.species) byName.putIfAbsent(s.name, s)
    fun move(rows: List<Pair<Candidate, TraitSummary>>) = rows.mapNotNull { (c, _) ->
        byName[c.species.name]?.let { s -> Candidate(s, c.p) to summary(s.i) }
    }
    return first.copy(inTop = move(first.inTop), also = move(first.also))
}
