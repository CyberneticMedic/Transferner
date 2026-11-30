package io.github.cyberneticmedic.transferner.data

import io.github.cyberneticmedic.transferner.core.DeviceInfo
import io.github.cyberneticmedic.transferner.core.DevicePlanner
import io.github.cyberneticmedic.transferner.core.Plan
import io.github.cyberneticmedic.transferner.core.SpeciesModels
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import java.io.File
import java.io.IOException

/**
 * The model download of this process (D-051). One at a time; the work runs in [DownloadService], a dataSync
 * foreground service, so leaving the app, the screen turning off or a swipe from Recents does not stop it
 * (0.7.2 ran it in the ViewModel, and Android 15+ cut its network once the app left the foreground: D-050's runs
 * at 21:05 and 21:13). Screens observe [state]; a ViewModel created during or after a download (the app reopened)
 * sees the same state. BundleRepository's process lock still serialises it with load()'s repair.
 *
 * Plain Kotlin, so the state machine is unit-tested; the service is the only Android part ([start]'s launcher).
 */
class DownloadController {
    sealed interface State {
        data object Idle : State
        /** [p] is null until the first file starts; [server] is null until a bundle server answered. */
        data class Running(val p: Progress?, val server: String?) : State
        /** [seq] lets a ViewModel tell a result it has handled from a new one. */
        data class Done(val version: String, val variant: String, val server: String, val seq: Long) : State
        /** [cancelled]: the user's Cancel (no error to show). */
        data class Failed(val message: String, val cancelled: Boolean, val seq: Long) : State
    }

    /**
     * What to download. [resolve] probes the bundle servers ([prefer] first; blocking, inside the service's job, not
     * on the tap) and [choose] picks the species-model variant from the server's species.json. Neither may hold a
     * ViewModel: the request outlives the screen that made it.
     */
    class Request(
        val root: File,
        val prefer: String,
        val appVersion: Long,
        val resolve: (String) -> String,
        val choose: (SpeciesModels) -> String,
    )

    private val _state = MutableStateFlow<State>(State.Idle)
    val state: StateFlow<State> = _state
    private var pending: Request? = null                 // guarded by this
    private var seq = 0L                                 // guarded by this
    @Volatile private var cancelled = false
    @Volatile private var stopReason: String? = null

    val running: Boolean get() = _state.value is State.Running

    /**
     * Called from the Download tap, while the app is visible: [launch] must start the foreground service at once
     * (Android 12+ refuses one started from the background), so nothing here suspends or touches the network.
     * Returns null when started, else why not. If [launch] throws, the state is reset to Failed, so a later
     * tap can start again (the 0.7.3 prototype stayed Running with no service).
     */
    fun start(req: Request, launch: () -> Unit): String? {
        synchronized(this) {
            if (_state.value is State.Running) return "A model download is already running."
            pending = req
            cancelled = false
            stopReason = null
            _state.value = State.Running(null, null)
        }
        return try {
            launch()
            null
        } catch (e: Exception) {
            val why = "Could not start the model download: ${e.message ?: e.javaClass.simpleName}"
            fail(why)
            why
        }
    }

    /**
     * The user's Cancel, or [reason] when Android stops the service (then it is reported as a failure). The first
     * stop of a download wins: onTimeout's reason is not replaced by onDestroy's generic one a few ms later while
     * the job unwinds, and a user Cancel stays a cancel if the system then stops the service. start() clears it.
     */
    fun cancel(reason: String? = null) {
        synchronized(this) {
            if (cancelled) return
            stopReason = reason
            cancelled = true
        }
    }

    /** The service takes the request it was started for (null when it was started without one). */
    fun take(): Request? = synchronized(this) { pending.also { pending = null } }

    fun hasPending(): Boolean = synchronized(this) { pending != null }

    /** The service could not run the request (for example startForeground was refused): drop it and say why. */
    fun fail(message: String) {
        synchronized(this) {
            pending = null
            if (_state.value is State.Running) _state.value = State.Failed(message, false, ++seq)
        }
    }

    /** The service's job (blocking, on an IO thread): probe the servers, download, and end in Done or Failed. */
    fun run(req: Request, onProgress: (Progress) -> Unit = {}) {
        val end: State = try {
            if (cancelled) throw DownloadCancelled()
            val server = req.resolve(req.prefer)
            _state.value = State.Running(null, server)
            val (v, variant) = BundleRepository(req.root, req.appVersion)
                .download(server, req.choose, req.appVersion, cancel = { cancelled }) { p ->
                    _state.value = State.Running(p, server)
                    onProgress(p)
                }
            State.Done(v, variant, server, 0)
        } catch (e: Throwable) {
            val byUser = e is DownloadCancelled && stopReason == null
            State.Failed(when {
                byUser -> "Model download cancelled."
                e is DownloadCancelled -> stopReason!!
                else -> e.message ?: e.toString()
            }, byUser, 0)
        }
        synchronized(this) {
            _state.value = when (end) {
                is State.Done -> end.copy(seq = ++seq)
                is State.Failed -> end.copy(seq = ++seq)
                else -> end
            }
        }
    }

    companion object {
        /** The seq of a finished state, or null while idle or running. */
        fun seqOf(s: State): Long? = when (s) { is State.Done -> s.seq; is State.Failed -> s.seq; else -> null }

        /** Blocking: a reachable bundle server, [prefer] first, then the home network, then the tailnet (Servers). */
        fun reachableServer(prefer: String): String {
            val tried = Servers.candidates(prefer)
            return Servers.firstReachable(tried)
                ?: throw IOException("no bundle server answered (tried ${tried.joinToString()}); away from home, turn on Tailscale")
        }

        /**
         * The plan a download picks its variant with: the stored one (it may be a fallback, or chosen in Settings)
         * when the server has its variant, else a fresh plan for [device]. Same rule as 0.7.2's planFor, which also
         * read the profile only when no stored plan fits ([device] may probe the GPU).
         */
        fun planFor(stored: Plan?, models: SpeciesModels, device: () -> DeviceInfo): Plan =
            if (stored != null && models[stored.speciesVariant] != null) stored else DevicePlanner.plan(device(), models.variants)
    }
}

/** The process-wide controller: every ViewModel, the service and its notification use this one. */
val Downloads = DownloadController()
