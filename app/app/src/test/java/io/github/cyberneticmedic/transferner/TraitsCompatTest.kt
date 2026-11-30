package io.github.cyberneticmedic.transferner

import io.github.cyberneticmedic.transferner.core.BundleJson
import io.github.cyberneticmedic.transferner.core.Candidate
import io.github.cyberneticmedic.transferner.core.Catalog
import io.github.cyberneticmedic.transferner.core.DetectorMeta
import io.github.cyberneticmedic.transferner.core.Species
import io.github.cyberneticmedic.transferner.core.Trait
import io.github.cyberneticmedic.transferner.core.TraitSummary
import io.github.cyberneticmedic.transferner.core.WarningIndex
import io.github.cyberneticmedic.transferner.core.cautionHeadline
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * D-051 compatibility: on a catalog without the new fields (every bundle up to 0.8), app 0.7.3's warnings equal
 * app 0.7.2's (Reference072.kt) for every species outside the carrot family, and inside it no species' banner or
 * chip rank and no genus' live level falls (rule d). No genus stops buzzing in walk mode either: 0.7.2 buzzes for
 * its live level-2 genera, 0.7.3 for buzz level 2 (human-scoped rows only, user decision 4), which on these
 * catalogs is the live level. The bundle 0.8 check reads $TRANSFERNER_DATA/bundle/0.8 and skips when it is absent.
 */
class TraitsCompatTest {
    /** cautionHeadline's order: 4 poisonous, 3 relative of poisonous, 2 mildly toxic, 1 relative of mild, 0.5 conditions. */
    private fun bannerRank(t: TraitSummary) = when {
        t.serious -> 4.0
        t.relativeSerious || t.congener?.serious == true -> 3.0
        t.toxic -> 2.0
        t.relative || t.congener != null -> 1.0
        t.conditionalParts.isNotEmpty() -> 0.5
        else -> 0.0
    }
    private fun bannerRank(t: TraitSummary072) = when {
        t.serious -> 4.0
        t.relativeSerious || t.congener?.serious == true -> 3.0
        t.toxic -> 2.0
        t.relative || t.congener != null -> 1.0
        t.conditionalParts.isNotEmpty() -> 0.5
        else -> 0.0
    }
    /** The chip's branch: poisonous 5, relative of poisonous 4, mild 3, union or relative of mild 2, conditions 1. */
    private fun chipRank(t: TraitSummary) = when {
        t.relative -> if (t.relativeSerious) 4 else 2
        !t.hasData -> 0
        t.serious -> 5
        t.toxic -> 3
        t.congener != null -> 2
        t.conditionalParts.isNotEmpty() -> 1
        else -> 0
    }
    private fun chipRank(t: TraitSummary072) = when {
        t.relative -> if (t.relativeSerious) 4 else 2
        !t.hasData -> 0
        t.serious -> 5
        t.toxic -> 3
        t.congener != null -> 2
        t.conditionalParts.isNotEmpty() -> 1
        else -> 0
    }

    private class Diff(val outside: List<String>, val apiaceaeChanged: List<String>, val weakened: List<String>,
                       val genusChanged: List<String>, val compared: Int)

    private fun compare(catalog: Catalog, genera: List<Pair<String, String>>): Diff {
        val idx = WarningIndex(catalog)
        val ref = WarningIndex072(catalog)
        val outside = ArrayList<String>(); val changed = ArrayList<String>(); val weakened = ArrayList<String>()
        var compared = 0
        for (s in catalog.species) {
            val n = TraitSummary.of(s, idx)
            val o = TraitSummary072.of(s, ref)
            val hn = cautionHeadline(listOf(Candidate(s, 0.5f) to n))
            val ho = cautionHeadline072(listOf(Candidate(s, 0.5f) to o))
            val now = listOf(n.chip, n.detail, n.chipKind, n.needsCaution, n.toxic, n.serious, n.severity, n.relative, n.relativeSerious,
                n.relativeLevel, n.congener?.line, n.congener?.parts, n.congener?.severity, n.congener?.species?.map { it.i }, n.toxicParts, hn,
                n.relatives.map { it.first.i to it.second.chip })
            val old = listOf(o.chip, o.detail, o.chipKind, o.needsCaution, o.toxic, o.serious, o.severity, o.relative, o.relativeSerious,
                o.relativeLevel, o.congener?.line, o.congener?.parts, o.congener?.severity, o.congener?.species?.map { it.i }, o.toxicParts, ho,
                o.relatives.map { it.first.i to it.second.chip })
            if (s.family in WarningIndex.RISKY_FAMILIES) {
                if (now != old) changed.add("${s.name}: '${o.chip}' -> '${n.chip}' | $ho -> $hn")
                if (bannerRank(n) < bannerRank(o) || chipRank(n) < chipRank(o)) weakened.add("${s.name}: $ho -> $hn, '${o.chip}' -> '${n.chip}'")
            } else {
                compared++
                if (now != old) outside.add("${s.name}:\n  0.7.2 $old\n  0.7.3 $now")
            }
        }
        val genusChanged = ArrayList<String>()
        for ((g, f) in genera.distinct()) {
            val a = ref.warnLevel(g, f); val b = idx.warnLevel(g, f); val z = idx.buzzLevel(g, f)
            if (a == 2 && z != 2) weakened.add("buzz $g|$f: 0.7.2 buzzes (level 2), buzz level now $z")
            if (z != b) outside.add("buzz $g|$f: $z, live level $b (a catalog without USDA rows)")
            if (f !in WarningIndex.RISKY_FAMILIES) { if (a != b) outside.add("live $g|$f: $a -> $b") }
            else if (b < a) weakened.add("live $g|$f: $a -> $b")
            else if (b != a) genusChanged.add("$g $a -> $b")
        }
        return Diff(outside, changed, weakened, genusChanged, compared)
    }

    @Test fun bundle08CatalogGivesApp072SummariesOutsideTheCarrotFamily() {
        val dir = File(System.getProperty("transferner.data").orEmpty(), "bundle/0.8")
        assumeTrue("bundle 0.8 not found at $dir", File(dir, "catalog.json").exists())
        val catalog = BundleJson.decodeFromString<Catalog>(File(dir, "catalog.json").readText())
        val genera = catalog.species.map { it.genus to it.family }.toMutableList()
        File(dir, "detector.json").takeIf { it.exists() }?.let { f ->
            val d = BundleJson.decodeFromString<DetectorMeta>(f.readText())
            d.genera.indices.forEach { genera.add(d.genera[it] to d.families[d.familyOf[it]]) }
        }
        val r = compare(catalog, genera)
        println("bundle 0.8: ${r.compared} species outside the carrot family compared; carrot family: ${r.apiaceaeChanged.size} species changed, " +
            "live levels raised: ${r.genusChanged.distinct()}")
        r.apiaceaeChanged.forEach { println("  $it") }
        assertTrue(r.outside.take(10).joinToString("\n"), r.outside.isEmpty())
        assertTrue(r.weakened.joinToString("\n"), r.weakened.isEmpty())
        assertTrue(r.compared > 4000)
        // the intended fix: wild carrot warns like hemlock, live and at capture
        val dc = catalog.species.first { it.name == "Daucus carota" }
        val t = TraitSummary.of(dc, WarningIndex(catalog))
        assertTrue(t.congener!!.serious)
        assertEquals("Caution: relative of a poisonous species", cautionHeadline(listOf(Candidate(dc, 0.5f) to t)))
        assertTrue(t.detail, t.detail.contains("Hemlock"))
        assertEquals(2, WarningIndex(catalog).warnLevel("Daucus", "Apiaceae"))
    }

    /** The same check on small catalogs, so it runs without the data folder too. */
    @Test fun syntheticOldCatalogsMatchApp072() {
        fun tox(part: String, sev: String, c: Int = 0) = Trait(part = part, category = "toxic", ingestionToxic = 1, contactToxic = c, severity = sev)
        fun cond(part: String, g: Boolean = false) = Trait(part = part, category = "conditional", genusLevel = g)
        fun ed(part: String) = Trait(part = part, category = "edible")
        val sp = listOf(
            Species(0, "Prunus mexicana", "Mexican plum", "Prunus", "Rosaceae", traits = listOf(cond("fruit", true), cond("flower", true))),
            Species(1, "Prunus americana", "American plum", "Prunus", "Rosaceae", traits = listOf(cond("fruit"), tox("leaf", "moderate"), tox("seed", "moderate"))),
            Species(2, "Prunus caroliniana", "cherry laurel", "Prunus", "Rosaceae", traits = listOf(tox("leaf", "high"), tox("stem", "high"))),
            Species(3, "Prunus umbellata", "flatwoods plum", "Prunus", "Rosaceae"),
            Species(4, "Prunus mexicana", "Mexican plum", "Prunus", "Rosaceae", traits = listOf(cond("fruit", true))),
            Species(5, "Tradescantia ohiensis", "Ohio spiderwort", "Tradescantia", "Commelinaceae", traits = listOf(ed("leaf"), ed("stem"))),
            Species(6, "Tradescantia virginiana", "Virginia spiderwort", "Tradescantia", "Commelinaceae", traits = listOf(cond("flower"), tox("sap", "low", 1))),
            Species(7, "Ilex glabra", "inkberry", "Ilex", "Aquifoliaceae", traits = listOf(tox("whole", "low"), tox("fruit", "low"))),
            Species(8, "Ilex vomitoria", "yaupon", "Ilex", "Aquifoliaceae", traits = listOf(tox("fruit", "low"))),
            Species(9, "Quercus alba", "white oak", "Quercus", "Fagaceae", traits = listOf(cond("fruit"), tox("leaf", ""))),
            Species(10, "Quercus rubra", "red oak", "Quercus", "Fagaceae", traits = listOf(cond("fruit"))),
            Species(11, "Toxicodendron radicans", "poison ivy", "Toxicodendron", "Anacardiaceae", traits = listOf(tox("leaf", "high", 1))),
            Species(12, "Toxicodendron pubescens", "poison oak", "Toxicodendron", "Anacardiaceae"),
            Species(13, "Ficus carica", "fig", "Ficus", "Moraceae", traits = listOf(ed("fruit"), Trait(part = "sap", category = "toxic", contactToxic = 1, severity = "low"))),
            Species(14, "Conium maculatum", "poison hemlock", "Conium", "Apiaceae", traits = listOf(tox("root", "high"))),
            Species(15, "Daucus carota", "wild carrot", "Daucus", "Apiaceae", traits = listOf(cond("root"), tox("leaf", "low", 1))),
            Species(16, "Ptilimnium capillaceum", "mock bishop's weed", "Ptilimnium", "Apiaceae"),
            Species(17, "Zizia aurea", "golden alexanders", "Zizia", "Apiaceae", traits = listOf(ed("flower"))),
            Species(18, "Sambucus canadensis", "elderberry", "Sambucus", "Adoxaceae", traits = listOf(ed("fruit"))),
            Species(19, "Sambucus racemosa", "red elderberry", "Sambucus", "Adoxaceae", traits = listOf(Trait(part = "berries", category = "toxic", ingestionToxic = 1, severity = "high"))),
        )
        val c = Catalog(sp)
        val r = compare(c, sp.map { it.genus to it.family })
        assertTrue(r.outside.joinToString("\n"), r.outside.isEmpty())
        assertTrue(r.weakened.joinToString("\n"), r.weakened.isEmpty())
        assertEquals(16, r.compared)
        // inside the carrot family: every species with rows gains the family union (wild carrot and golden alexanders
        // name poison hemlock; the hemlock itself names wild carrot's mild leaf); Daucus warns at 2
        assertEquals(listOf("Daucus 1 -> 2"), r.genusChanged)
        assertEquals(r.apiaceaeChanged.joinToString("\n"), 3, r.apiaceaeChanged.size)
    }

    /**
     * Rule (d) from the app's side, opt-in: TRANSFERNER_NEW_CATALOG = a new catalog.json (with USDA rows). Against
     * bundle 0.8's catalog under app 0.7.2's rules, no species' banner or chip rank and no genus' live level may
     * fall under app 0.7.3's rules. The bundle build's own gate is the Python one; this checks the Kotlin side.
     */
    @Test fun aNewCatalogNeverWeakensAWarning() {
        val path = System.getenv("TRANSFERNER_NEW_CATALOG").orEmpty()
        val oldF = File(System.getProperty("transferner.data").orEmpty(), "bundle/0.8/catalog.json")
        assumeTrue("set TRANSFERNER_NEW_CATALOG to a catalog.json", path.isNotBlank() && File(path).exists() && oldF.exists())
        val old = BundleJson.decodeFromString<Catalog>(oldF.readText())
        val new = BundleJson.decodeFromString<Catalog>(File(path).readText())
        val ref = WarningIndex072(old); val idx = WarningIndex(new)
        val oldBy = old.species.associateBy { it.i }
        val weakened = ArrayList<String>(); val raised = ArrayList<String>(); val chips = ArrayList<String>()
        for (s in new.species) {
            val os = oldBy[s.i] ?: continue
            val o = TraitSummary072.of(os, ref); val n = TraitSummary.of(s, idx)
            if (bannerRank(n) < bannerRank(o) || chipRank(n) < chipRank(o)) weakened.add("${s.name}: '${o.chip}' -> '${n.chip}'")
            else if (bannerRank(n) > bannerRank(o) || chipRank(n) > chipRank(o)) raised.add(s.name)
            if (n.broad.isNotEmpty()) chips.add("%-26s %-70s | %s".format(s.name, n.chip, n.detail))
        }
        val genera = (old.species + new.species).map { it.genus to it.family }.distinct()
        var up = 0; var buzzOld = 0; var buzzNew = 0
        for ((g, f) in genera) {
            val a = ref.warnLevel(g, f); val b = idx.warnLevel(g, f); val z = idx.buzzLevel(g, f)
            if (b < a) weakened.add("live $g|$f: $a -> $b") else if (b > a) up++
            // user decision 4: no genus may stop buzzing (0.7.2 buzzes for its live level 2)
            if (a == 2 && z != 2) weakened.add("buzz $g|$f: 0.7.2 buzzes, buzz level now $z")
            if (a == 2) buzzOld++
            if (z == 2) buzzNew++
        }
        chips.forEach { println(it) }
        println("new catalog: ${raised.size} species with more caution, $up genera with a higher live level, " +
            "walk-buzz genera $buzzOld -> $buzzNew, ${weakened.size} weakened")
        assertTrue(weakened.take(30).joinToString("\n"), weakened.isEmpty())
    }
}
