package io.github.cyberneticmedic.transferner

import io.github.cyberneticmedic.transferner.core.Box
import io.github.cyberneticmedic.transferner.core.BoxRules
import io.github.cyberneticmedic.transferner.core.BundleJson
import io.github.cyberneticmedic.transferner.core.Tuning
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import kotlin.random.Random

/**
 * D-051 box rules: the tunable frame-fill exemption (contain_exempt_fill), symmetric containment
 * (contain_outer_ratio, rule C3; C4a = exemption off + C3), and the candidate and shown counts. The defaults must
 * be app 0.7.2 exactly, and organize must match the Python replica on the shared fixture.
 */
class BoxRulesTest {
    private val size = 448
    private val t = Tuning()

    private fun randomBox(r: Random): Box {
        // a mix of small parts, plants and frame-filling boxes, some nested by construction below
        val w = size * (0.05f + 0.95f * r.nextFloat())
        val h = size * (0.05f + 0.95f * r.nextFloat())
        val x0 = r.nextFloat() * (size - w)
        val y0 = r.nextFloat() * (size - h)
        return Box(x0, y0, x0 + w, y0 + h, r.nextFloat())
    }

    private fun randomCands(r: Random): List<Box> {
        val out = ArrayList<Box>()
        repeat(r.nextInt(0, 9)) {
            val b = if (out.isNotEmpty() && r.nextFloat() < 0.4f) {
                // a box inside (or around) an earlier one
                val o = out[r.nextInt(out.size)]
                val f = 0.2f + 0.7f * r.nextFloat()
                val w = (o.x1 - o.x0) * f; val h = (o.y1 - o.y0) * f
                val x0 = o.x0 + r.nextFloat() * (o.x1 - o.x0 - w); val y0 = o.y0 + r.nextFloat() * (o.y1 - o.y0 - h)
                if (r.nextBoolean()) Box(x0, y0, x0 + w, y0 + h, r.nextFloat())
                else Box(maxOf(0f, o.x0 - 20f), maxOf(0f, o.y0 - 20f), minOf(size.toFloat(), o.x1 + 20f), minOf(size.toFloat(), o.y1 + 20f), r.nextFloat())
            } else randomBox(r)
            out.add(b)
        }
        if (r.nextFloat() < 0.3f) out.add(Box(0f, 0f, size.toFloat(), size * (0.8f + 0.2f * r.nextFloat()), r.nextFloat()))
        return out.sortedByDescending { it.score }
    }

    @Test fun defaultsAreApp072OnRandomCandidates() {
        assertEquals(0.8f, t.containExemptFill); assertEquals(0f, t.containOuterRatio)
        assertEquals(6, t.maxCandidates); assertEquals(3, t.maxShown)
        val r = Random(51)
        var nonTrivial = 0
        repeat(20_000) {
            val cands = randomCands(r)
            val tu = Tuning(secondaryOffset = r.nextFloat() * 0.3f, secondaryFloor = r.nextFloat() * 0.6f, containment = 0.3f + 0.7f * r.nextFloat())
            val thr = r.nextFloat() * 0.6f
            val max = r.nextInt(1, 6)
            val ref = BoxRules072.organize(cands, thr, tu, size, max)
            val now = BoxRules.organize(cands, thr, tu, size, max)
            assertEquals(ref.size, now.size)
            ref.zip(now).forEach { (a, b) -> assertSame(a, b) }
            if (ref.size in 1 until cands.size) nonTrivial++
        }
        assertTrue("random cases exercised the rules: $nonTrivial", nonTrivial > 5_000)
    }

    @Test fun symmetricContainmentReplacesThePartsInsideALaterPlant() {
        // a leaf and a flower scored above their plant (D-049: 734 such part boxes survive today's rule)
        val leaf = Box(100f, 100f, 160f, 160f, 0.7f)
        val flower = Box(200f, 120f, 240f, 170f, 0.65f)
        val plant = Box(80f, 80f, 300f, 300f, 0.6f)
        val cands = listOf(leaf, flower, plant)
        assertEquals(cands, BoxRules.organize(cands, 0.25f, t, size))                                 // 0.7.2: all three
        // 0.6 >= 0.8 x 0.7 and >= 0.8 x 0.65: the plant replaces both
        assertEquals(listOf(plant), BoxRules.organize(cands, 0.25f, t.copy(containOuterRatio = 0.8f), size))
        // at 0.9 only the flower (0.6 >= 0.585) is replaced; the leaf (0.63) stays; kept order: remaining, then the plant
        assertEquals(listOf(leaf, plant), BoxRules.organize(cands, 0.25f, t.copy(containOuterRatio = 0.9f), size))
        // after a replacement a later box inside the plant is still dropped by plain containment
        val bud = Box(120f, 200f, 150f, 240f, 0.55f)
        assertEquals(listOf(plant), BoxRules.organize(cands + bud, 0.25f, t.copy(containOuterRatio = 0.8f), size))
    }

    @Test fun aFrameFillingBoxNeverReplacesASmallerOne() {
        val leaf = Box(100f, 100f, 160f, 160f, 0.7f)
        val frame = Box(0f, 0f, 448f, 440f, 0.65f)                       // >= 0.8 of the frame: the guard
        val rules = BoxRules.organize(listOf(leaf, frame), 0.25f, t.copy(containOuterRatio = 0.8f), size)
        assertEquals(listOf(leaf, frame), rules)
        assertTrue(BoxRules.fillsFrame(frame, size))
    }

    @Test fun exemptFillAboveOneDropsBoxesInsideAFrameFillingPlant() {
        val frame = Box(0f, 0f, 448f, 440f, 0.9f)
        val flower = Box(100f, 100f, 200f, 200f, 0.8f)
        assertEquals(2, BoxRules.organize(listOf(frame, flower), 0.25f, t, size).size)              // 0.7.2: exempt
        val c4a = t.copy(containExemptFill = 1.01f, containOuterRatio = 0.8f)
        assertEquals(listOf(frame), BoxRules.organize(listOf(frame, flower), 0.25f, c4a, size))
        // C1 (exemption off, no symmetric rule) does the same here
        assertEquals(listOf(frame), BoxRules.organize(listOf(frame, flower), 0.25f, t.copy(containExemptFill = 1.01f), size))
        // the bracket test keeps its fixed 0.8 whatever the tuning says
        assertTrue(BoxRules.fillsFrame(frame, size))
    }

    @Test fun theNewKeysParseFromTuningJsonAndDefaultWhenAbsent() {
        val u = BundleJson.decodeFromString<Tuning>("""{"containment":0.8,"contain_exempt_fill":1.01,"contain_outer_ratio":0.8,
            "max_candidates":8,"max_shown":2,"some_future_key":1}""")
        assertEquals(1.01f, u.containExemptFill); assertEquals(0.8f, u.containOuterRatio)
        assertEquals(8, u.maxCandidates); assertEquals(2, u.maxShown)
        val old = BundleJson.decodeFromString<Tuning>("""{"presence_boxes":0.5233,"secondary_offset":0.15,"secondary_floor":0.4,"containment":0.8}""")
        assertEquals(Tuning(presenceBoxes = 0.5233f), old)
        // bundle 0.8's own tuning.json, when present
        val f = File(System.getProperty("transferner.data").orEmpty(), "bundle/0.8/tuning.json")
        if (f.exists()) {
            val b = BundleJson.decodeFromString<Tuning>(f.readText())
            assertEquals(0.8f, b.containExemptFill); assertEquals(0f, b.containOuterRatio); assertEquals(6, b.maxCandidates); assertEquals(3, b.maxShown)
        }
    }

    /** tests/fixtures/box_rules_parity.json, written by the Python replica (train_detector.app_boxes); skipped when absent. */
    @Test fun matchesThePythonReplica() {
        val f = File(System.getenv("TRANSFERNER_BOX_PARITY") ?: "../../tests/fixtures/box_rules_parity.json")
        assumeTrue("box parity fixture not found at ${f.absolutePath}", f.exists())
        val root = BundleJson.parseToJsonElement(f.readText()).jsonObject
        val size = root["size"]!!.jsonPrimitive.int
        val cases = root["cases"]!!.jsonArray
        assertTrue("at least 300 cases, got ${cases.size}", cases.size >= 300)
        val bad = ArrayList<String>()
        for ((n, el) in cases.withIndex()) {
            val c = el.jsonObject
            val cands = c["cands"]!!.jsonArray.map { b -> b.jsonArray.map { it.jsonPrimitive.float }.let { Box(it[0], it[1], it[2], it[3], it[4]) } }
            val tu = BundleJson.decodeFromJsonElement(Tuning.serializer(), c["tuning"] as JsonObject)
            val max = c["max"]?.jsonPrimitive?.int ?: 4
            val got = BoxRules.organize(cands, c["primary_thr"]!!.jsonPrimitive.float, tu, size, max)
                .map { k -> cands.indexOfFirst { it === k } }
            val want = c["expect"]!!.jsonArray.map { it.jsonPrimitive.int }
            if (got != want) bad.add("case $n: kotlin $got, python $want")
        }
        println("box parity: ${cases.size - bad.size} of ${cases.size} cases match")
        assertTrue(bad.take(20).joinToString("\n"), bad.isEmpty())
    }
}
