package io.github.cyberneticmedic.transferner.data

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/** A download stopped by its cancel check (the user's Cancel, or Android stopping the service). Its .part files stay. */
class DownloadCancelled(message: String = "download cancelled") : IOException(message)

/**
 * One file over HTTP into a `.part` file, checked against its size and SHA-256 before the caller renames it
 * into place (D-051). A `.part` left by an interrupted run is resumed with `Range: bytes=N-`:
 *  - 206 for exactly that offset and file size: only the rest is fetched, and the hash is seeded with the bytes on disk;
 *  - 200 (a server without Range support, like the bundle server before D-051): the whole file, written from byte 0;
 *  - 416, or a 206 for another range: the `.part` is dropped and the file fetched whole;
 *  - a resumed file whose SHA-256 is wrong (a bad prefix) is fetched whole once more before it counts as a failure.
 * Response bodies are read to the end and closed, so HTTP/1.1 keep-alive can reuse the connection.
 */
object HttpFetch {
    private val CONTENT_RANGE = Regex("""bytes (\d+)-(\d+)/(\d+|\*)""")

    /**
     * Blocking. Leaves [part] holding exactly [bytes] bytes whose SHA-256 is [sha256], or throws (IOException,
     * [DownloadCancelled]). [onBytes] gets every byte counted towards the file, and a negative count when bytes
     * counted earlier are thrown away (a bad prefix), so a caller's total stays right.
     */
    fun fetch(url: String, part: File, bytes: Long, sha256: String, stopped: () -> Boolean = { false }, onBytes: (Long) -> Unit = {}) {
        part.parentFile?.mkdirs()
        if (part.length() > bytes) part.delete()
        if (part.length() == bytes) {                       // killed between the last write and the rename
            if (sha256(part) == sha256) { onBytes(bytes); return }
            part.delete()
        }
        var have = part.length()
        var counted = 0L
        fun count(n: Long) { counted += n; onBytes(n) }
        fun uncount() { if (counted != 0L) onBytes(-counted); counted = 0 }
        while (true) {
            if (stopped()) throw DownloadCancelled()
            val resuming = have > 0
            val c = open(url, if (resuming) have else 0)
            val code = c.responseCode
            val append = when {
                code == 200 -> false
                code == 206 && resuming && rangeMatches(c.getHeaderField("Content-Range"), have, bytes) -> true
                resuming && (code == 206 || code == 416) -> {      // not the range we asked for: start over without Range
                    if (code == 416) discard(c) else c.disconnect()     // a wrong 206 body can be large: drop the connection
                    part.delete(); have = 0; continue
                }
                else -> { discard(c); throw IOException("HTTP $code for $url") }
            }
            val md = MessageDigest.getInstance("SHA-256")
            if (append) {
                hashInto(md, part)
                count(have)
            } else have = 0
            val buf = ByteArray(1 shl 16)
            c.inputStream.use { inp ->
                FileOutputStream(part, append).use { out ->
                    while (true) {
                        if (stopped()) throw DownloadCancelled()
                        val n = inp.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n); md.update(buf, 0, n); count(n.toLong())
                    }
                }
            }
            if (part.length() == bytes && hex(md.digest()) == sha256) return
            part.delete()
            uncount()
            if (append) { have = 0; continue }                   // the kept prefix was bad: one full fetch
            throw IOException("checksum mismatch for ${url.substringAfterLast('/')}")
        }
    }

    /** A GET (with "Range: bytes=[from]-" when [from] > 0); the caller reads or [discard]s the body. */
    fun open(url: String, from: Long = 0): HttpURLConnection {
        val c = URL(url).openConnection() as HttpURLConnection
        c.connectTimeout = 10_000
        c.readTimeout = 60_000
        c.setRequestProperty("Accept-Encoding", "identity")    // byte ranges are of the file itself
        if (from > 0) c.setRequestProperty("Range", "bytes=$from-")
        return c
    }

    /** Reads and closes an unwanted response body (error or wrong range), so the connection can be reused. */
    fun discard(c: HttpURLConnection) {
        runCatching { (c.errorStream ?: c.inputStream)?.use { s -> val b = ByteArray(8192); while (s.read(b) >= 0) Unit } }
    }

    internal fun rangeMatches(header: String?, from: Long, bytes: Long): Boolean {
        val m = CONTENT_RANGE.matchEntire(header?.trim() ?: return false) ?: return false
        val (a, b, total) = m.destructured
        return a.toLongOrNull() == from && b.toLongOrNull() == bytes - 1 && (total == "*" || total.toLongOrNull() == bytes)
    }

    private fun hashInto(md: MessageDigest, f: File) {
        f.inputStream().use { inp -> val b = ByteArray(1 shl 16); while (true) { val n = inp.read(b); if (n < 0) break; md.update(b, 0, n) } }
    }

    fun sha256(f: File): String = MessageDigest.getInstance("SHA-256").also { hashInto(it, f) }.digest().let(::hex)

    private fun hex(d: ByteArray) = d.joinToString("") { "%02x".format(it) }
}
