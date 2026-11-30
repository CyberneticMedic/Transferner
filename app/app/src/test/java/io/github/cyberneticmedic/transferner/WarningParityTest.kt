package io.github.cyberneticmedic.transferner

import io.github.cyberneticmedic.transferner.core.BundleJson
import io.github.cyberneticmedic.transferner.core.Catalog
import io.github.cyberneticmedic.transferner.core.TraitSummary
import io.github.cyberneticmedic.transferner.core.WarningIndex
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.int
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * D-051 parity with the Python warning replica (eval/warning_flags.py): tests/fixtures/warning_parity.json holds a
 * synthetic catalog and, per species, the fields the replica computes, plus per genus|family the live level and the
 * walk-mode buzz level (user decision 4: human sources only). Every field must be present and match: a key the
 * fixture lacks is a failure, never a skip. Skipped only when the fixture file is absent. TRANSFERNER_WARNING_PARITY
 * points it at another fixture (the full catalog, written in the scratchpad).
 */
class WarningParityTest {
    /** What the replica's Summary.fields() writes, from TraitSummary.of; congener parts sorted as Python sorts them. */
    private fun fields(t: TraitSummary): Map<String, JsonElement> = mapOf(
        "toxic" to JsonPrimitive(t.toxic), "serious" to JsonPrimitive(t.serious), "severity" to JsonPrimitive(t.severity),
        "relative" to JsonPrimitive(t.relative), "relative_serious" to JsonPrimitive(t.relativeSerious),
        "relative_level" to JsonPrimitive(t.relativeLevel),
        "congener" to JsonPrimitive(t.congener != null), "congener_serious" to JsonPrimitive(t.congener?.serious == true),
        "congener_severity" to JsonPrimitive(t.congener?.severity ?: ""),
        "congener_parts" to JsonArray(t.congener?.parts.orEmpty().sorted().map { JsonPrimitive(it) }),
        "needs_caution" to JsonPrimitive(t.needsCaution),
    )

    @Test fun everyFieldMatchesThePythonReplica() {
        val f = File(System.getenv("TRANSFERNER_WARNING_PARITY") ?: "../../tests/fixtures/warning_parity.json")
        assumeTrue("warning parity fixture not found at ${f.absolutePath}", f.exists())
        val root = BundleJson.parseToJsonElement(f.readText()).jsonObject
        val catalog = BundleJson.decodeFromJsonElement(Catalog.serializer(), root["catalog"]!!)
        assertTrue("at least 30 species, got ${catalog.species.size}", catalog.species.size >= 30)
        val idx = WarningIndex(catalog)
        val byI = catalog.species.associateBy { it.i }
        val expect = root["expect"]!!.jsonObject
        val bad = ArrayList<String>()
        val rows = expect["species"]!!.jsonArray
        // every catalog species has exactly one expect row, so a dropped or renamed row cannot pass silently
        val ids = rows.map { it.jsonObject["i"]!!.jsonPrimitive.int }
        assertEquals("expect rows vs catalog species", catalog.species.map { it.i }.sorted(), ids.sorted())
        for (el in rows) {
            val e = el.jsonObject
            val i = e["i"]!!.jsonPrimitive.int
            val s = byI[i] ?: run { bad.add("species $i: not in the catalog"); continue }
            val got = fields(TraitSummary.of(s, idx))
            // the fixture must hold exactly these keys: a missing or renamed one is a mismatch, not a skip
            val extra = e.keys - got.keys - "i"
            if (extra.isNotEmpty()) bad.add("${s.name} ($i): keys the Kotlin side does not check: $extra")
            for ((k, v) in got) {
                val want = e[k]
                if (want == null) { bad.add("${s.name} ($i) $k: missing from the fixture"); continue }
                if (want != v) bad.add("${s.name} ($i) $k: kotlin $v, python $want")
            }
        }
        val levels = expect["genus_level"]?.jsonObject.orEmpty()
        assertTrue("genus_level is missing or empty", levels.isNotEmpty())
        // every genus|family of the catalog has an expectation (the fixture may list more: detector-only genera)
        val missing = catalog.species.map { "${it.genus}|${it.family}" }.distinct() - levels.keys
        assertTrue("genus_level lacks $missing", missing.isEmpty())
        var buzz = 0
        for ((key, v) in levels) {
            val (g, fam) = key.split("|", limit = 2).let { it[0] to it.getOrElse(1) { "" } }
            val want = v as? JsonObject
            if (want == null) { bad.add("genus $key: expected an object {level, buzz_level}, got $v"); continue }
            for ((k, got) in listOf("level" to idx.warnLevel(g, fam), "buzz_level" to idx.buzzLevel(g, fam))) {
                val w = (want[k] as? JsonPrimitive)?.intOrNull
                if (w == null) bad.add("genus $key $k: missing from the fixture")
                else if (w != got) bad.add("genus $key $k: kotlin $got, python $w")
            }
            if (idx.buzzLevel(g, fam) == 2) buzz++
        }
        println("warning parity: ${rows.size} species, ${levels.size} genera ($buzz buzz), ${bad.size} mismatches")
        assertTrue(bad.take(30).joinToString("\n"), bad.isEmpty())
    }
}
