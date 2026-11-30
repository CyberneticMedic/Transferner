package io.github.cyberneticmedic.transferner

import io.github.cyberneticmedic.transferner.core.BundleJson
import io.github.cyberneticmedic.transferner.core.Candidate
import io.github.cyberneticmedic.transferner.core.Catalog
import io.github.cyberneticmedic.transferner.core.ChipKind
import io.github.cyberneticmedic.transferner.core.Species
import io.github.cyberneticmedic.transferner.core.Trait
import io.github.cyberneticmedic.transferner.core.TraitSummary
import io.github.cyberneticmedic.transferner.core.WarningIndex
import io.github.cyberneticmedic.transferner.core.cautionHeadline
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * D-051: USDA PLANTS Toxicity rows (people or livestock, no part or route) and the carrot-family fix.
 * (a) severity is the maximum over all toxic rows, USDA included; (b) only rows with propagate spread to relatives,
 * the genus union and the live level, while every toxic row flags its own species; (c) carrot family: the live
 * level is at least the family's, and a species with rows gets the family's cited toxic species in its union;
 * (e) a USDA row is worded as USDA's rating for people or livestock, never as a part or a route.
 */
class TraitsUsdaTest {
    private fun nc(part: String, sev: String, contact: Int = 0) =
        Trait(part = part, category = "toxic", ingestionToxic = 1, contactToxic = contact, severity = sev, source = NC)
    private fun cond(part: String) = Trait(part = part, category = "conditional", source = NC)
    private fun ed(part: String) = Trait(part = part, category = "edible", source = NC)
    private fun usda(word: String, cultivar: String = "", infra: Boolean = false): Trait {
        val sev = mapOf("Slight" to "low", "Moderate" to "moderate", "Severe" to "high").getValue(word)
        val level = if (cultivar.isNotEmpty()) "cultivar" else if (infra) "infraspecific" else ""
        return Trait(part = "unspecified", category = "toxic", ingestionToxic = 1, contactToxic = 0, severity = sev,
            conditions = "USDA PLANTS Toxicity: $word (people or livestock; part and route not stated)",
            source = "USDA PLANTS", url = "https://plants.usda.gov/plant-profile/XXXX/characteristics", accessed = "2026-11-29",
            scope = Trait.SCOPE_HUMANS_OR_LIVESTOCK, level = level, cultivar = cultivar,
            propagate = level.isEmpty() && sev != "low")
    }

    private val catalog = Catalog(listOf(
        Species(0, "Fagopyrum esculentum", "buckwheat", "Fagopyrum", "Polygonaceae",
            traits = listOf(cond("seed"), nc("fruit", "low", contact = 1), usda("Severe"))),
        Species(1, "Fagopyrum tataricum", "tartary buckwheat", "Fagopyrum", "Polygonaceae"),           // no rows: relative
        Species(2, "Gymnocladus dioicus", "Kentucky coffeetree", "Gymnocladus", "Fabaceae", traits = listOf(usda("Severe"))),
        Species(3, "Pyrus calleryana", "Callery pear", "Pyrus", "Rosaceae", traits = listOf(usda("Severe", cultivar = "Bradford"))),
        Species(4, "Pyrus communis", "pear", "Pyrus", "Rosaceae", traits = listOf(ed("fruit"))),
        Species(5, "Pyrus pyrifolia", "Asian pear", "Pyrus", "Rosaceae"),                               // no rows: not a relative
        Species(6, "Acer rubrum", "red maple", "Acer", "Sapindaceae", traits = listOf(ed("sap"), usda("Slight"))),
        Species(7, "Acer saccharum", "sugar maple", "Acer", "Sapindaceae", traits = listOf(ed("sap"))),
        Species(8, "Acer nigrum", "black maple", "Acer", "Sapindaceae"),
        Species(9, "Taxus baccata", "English yew", "Taxus", "Taxaceae",
            traits = listOf(nc("seed", "high"), usda("Moderate"), usda("Severe", cultivar = "Repandens"))),
        Species(10, "Taxus canadensis", "Canada yew", "Taxus", "Taxaceae", traits = listOf(ed("fruit"))),
        Species(11, "Kalmia latifolia", "mountain laurel", "Kalmia", "Ericaceae", traits = listOf(nc("leaf", "high"))),  // USDA "None": no row
        Species(12, "Rubus idaeus", "red raspberry", "Rubus", "Rosaceae", traits = listOf(ed("fruit"), usda("Slight", infra = true))),
        Species(13, "Sorghum bicolor", "sorghum", "Sorghum", "Poaceae", traits = listOf(nc("seed", "high"), usda("Moderate"))),
        Species(14, "Ficus carica", "fig", "Ficus", "Moraceae", traits = listOf(ed("fruit"), nc("sap", "low", 1))),
        // carrot family
        Species(20, "Conium maculatum", "poison hemlock", "Conium", "Apiaceae", traits = listOf(nc("leaf", "high", 1), nc("root", "high", 1), nc("seed", "high", 1))),
        Species(21, "Cicuta maculata", "water hemlock", "Cicuta", "Apiaceae", traits = listOf(nc("root", "high"), nc("stem", "high"))),
        Species(22, "Daucus carota", "wild carrot", "Daucus", "Apiaceae",
            traits = listOf(cond("root"), cond("leaf"), nc("leaf", "low", 1), nc("sap", "low", 1))),
        Species(23, "Daucus pusillus", "American wild carrot", "Daucus", "Apiaceae"),
        Species(24, "Zizia aurea", "golden alexanders", "Zizia", "Apiaceae", traits = listOf(ed("flower"))),
        Species(25, "Ptilimnium capillaceum", "mock bishop's weed", "Ptilimnium", "Apiaceae"),
    ))
    private val idx = WarningIndex(catalog)
    private fun of(i: Int) = TraitSummary.of(catalog.species.first { it.i == i }, idx)
    private fun headline(vararg i: Int) = cautionHeadline(i.map { n -> Candidate(catalog.species.first { it.i == n }, 0.5f) to of(n) })

    @Test fun usdaOnlySeverityIsSeriousButNamesNoPartOrRoute() {
        val t = of(2)
        assertTrue(t.toxic && t.serious && t.ingestionToxic && t.broadOnly)
        assertEquals("high", t.severity)
        assertEquals("Toxic (USDA: people or livestock) · high", t.chip)
        assertEquals("USDA PLANTS: toxic to people or livestock, Severe; part and route not stated", t.detail)
        assertFalse(t.chip.contains("eat") || t.detail.contains("eaten") || t.detail.contains("all parts"))
        assertEquals("Caution: a poisonous candidate", headline(2))
        assertEquals(2, idx.warnLevel("Gymnocladus", "Fabaceae"))                // species-level Severe spreads
    }

    @Test fun usdaRaisesTheSeverityAndKeepsTheSourcesApart() {
        val t = of(0)                                                          // NC: fruit low (touch and eat); USDA Severe
        assertEquals("high", t.severity); assertEquals("low", t.humanSeverity)
        assertTrue(t.serious && t.ingestionToxic && t.raisedByBroad)          // Poison Control follows serious, as before
        assertEquals("Seed edible as described · some parts mildly toxic · USDA: high (people or livestock)", t.chip)
        assertEquals("seed edible as described by the source; fruit listed as toxic to touch and eat (low); " +
            "USDA PLANTS: toxic to people or livestock, Severe; part and route not stated", t.detail)
        assertEquals("Caution: a poisonous candidate", headline(0))
        // the relative reads the serious level too: Severe species-level rows spread
        val rel = of(1)
        assertTrue(rel.relative && rel.relativeSerious)
        assertEquals("Relative of a poisonous species", rel.chip)
        assertEquals(2, idx.warnLevel("Fagopyrum", "Polygonaceae"))
    }

    @Test fun aHumanRowAtLeastAsSevereKeepsTodaysChipAndAddsTheUsdaLine() {
        val t = of(13)                                                         // NC high, USDA Moderate
        assertFalse(t.raisedByBroad)
        assertEquals("Poisonous if eaten · high", t.chip)
        assertEquals("seed listed as toxic to eat (high); USDA PLANTS: toxic to people or livestock, Moderate; part and route not stated", t.detail)
        assertEquals("Poisonous if eaten · high", of(11).chip)                  // USDA "None" made no row: NC stands
    }

    @Test fun aCultivarOnlyRatingFlagsItsSpeciesAndNothingElse() {
        val t = of(3)
        assertTrue(t.toxic && t.serious)
        assertEquals("Toxic cultivar (USDA: people or livestock) · high", t.chip)
        assertEquals("USDA PLANTS rates the cultivar 'Bradford' Severe for people or livestock; part and route not stated", t.detail)
        assertNull(of(4).congener)                                            // the edible pear gets no union from it
        assertEquals(ChipKind.EDIBLE, of(4).chipKind)
        assertFalse(of(5).relative)                                           // nor do pears without rows become relatives
        assertEquals("No trait data", of(5).chip)
        assertEquals(0, idx.warnLevel("Pyrus", "Rosaceae"))                   // walk mode and the live row: unchanged
    }

    @Test fun aSlightRatingFlagsItsSpeciesOnly() {
        val t = of(6)
        assertTrue(t.toxic && !t.serious && t.needsCaution)
        assertEquals("Sap edible · mildly toxic (USDA: people or livestock)", t.chip)
        assertEquals("sap edible; USDA PLANTS: toxic to people or livestock, Slight; part and route not stated", t.detail)
        assertEquals("Caution: rated mildly toxic for people or livestock", headline(6))
        assertNull(of(7).congener)                                            // sugar maple: no union from a Slight row
        assertFalse(of(8).relative)
        assertEquals(0, idx.warnLevel("Acer", "Sapindaceae"))
        // a human-scoped mild candidate beside it keeps today's headline
        assertEquals("Caution: some parts listed as mildly toxic", headline(6, 14))
    }

    @Test fun speciesAndCultivarRatingsAreSeparateRowsAndOnlyTheSpeciesOneSpreads() {
        val t = of(9)                                                          // NC seed high; USDA Moderate + cultivar Severe
        assertEquals("high", t.severity); assertFalse(t.raisedByBroad)
        assertEquals(listOf(
            "USDA PLANTS: toxic to people or livestock, Moderate; part and route not stated",
            "USDA PLANTS rates the cultivar 'Repandens' Severe for people or livestock; part and route not stated"), t.broadLines)
        val cg = of(10).congener!!                                            // Canada yew: NC seed high and USDA Moderate spread
        assertEquals(listOf("seed", "unspecified"), cg.parts)
        assertEquals("high", cg.severity)
        // NC's part keeps NC's severity; USDA's rating is its own clause (review finding 1)
        assertEquals("Other Taxus species: seed listed toxic (high), and USDA PLANTS rates English yew Moderate for people or " +
            "livestock (part and route not stated)", cg.line)
    }

    /** Review finding 1: a USDA rating must not lend its severity to the human source's parts ("all parts (moderate)"). */
    @Test fun theUnionWordsAUsdaRatingApartFromTheHumanParts() {
        val c = Catalog(listOf(
            Species(0, "Quercus alba", "white oak", "Quercus", "Fagaceae", traits = listOf(cond("fruit"), nc("leaf", "low"), nc("seed", "low"))),
            Species(1, "Quercus velutina", "black oak", "Quercus", "Fagaceae", traits = listOf(nc("whole", "low"))),
            Species(2, "Quercus stellata", "post oak", "Quercus", "Fagaceae", traits = listOf(usda("Moderate"))),
            Species(3, "Asclepias incarnata", "swamp milkweed", "Asclepias", "Apocynaceae", traits = listOf(usda("Moderate"))),
            Species(4, "Asclepias tuberosa", "butterfly weed", "Asclepias", "Apocynaceae", traits = listOf(ed("flower"))),
        ))
        val ix = WarningIndex(c)
        val oak = TraitSummary.of(c.species[0], ix).congener!!
        assertEquals(listOf("whole"), oak.humanParts); assertEquals("low", oak.humanSeverity)
        assertEquals("moderate", oak.severity); assertTrue(oak.serious)                  // the rating still spreads (rule b)
        assertEquals("Other Quercus species: all parts listed toxic (low), and USDA PLANTS rates post oak Moderate for people " +
            "or livestock (part and route not stated)", oak.line)
        assertTrue(oak.note, oak.note.contains("USDA PLANTS rates some of them as toxic to people or livestock"))
        assertEquals("Caution: relative of a poisonous species",
            cautionHeadline(listOf(Candidate(c.species[0], 0.5f) to TraitSummary.of(c.species[0], ix))))
        // USDA alone: no part, no "all parts", and the note says whose rating it is
        val mw = TraitSummary.of(c.species[4], ix).congener!!
        assertTrue(mw.broadOnly)
        assertEquals("Other Asclepias species: USDA PLANTS rates swamp milkweed Moderate for people or livestock (part and route not stated)", mw.line)
        assertFalse(mw.line.contains("all parts") || mw.line.contains("listed toxic"))
        assertTrue(mw.note, mw.note.startsWith("USDA PLANTS rates other species of the same genus as toxic to people or livestock"))
    }

    /**
     * Review finding 2: USDA's "unspecified" names no part, so an own rating covers a congener's only when it rates
     * the species itself at least as severely. A USDA Slight row of its own (which spreads nowhere) must not hide a
     * congener's spreading Moderate (D-038: false positives over false negatives).
     */
    @Test fun anOwnMilderRatingDoesNotHideACongenersRating() {
        val c = Catalog(listOf(
            Species(0, "Rhododendron canescens", "piedmont azalea", "Rhododendron", "Ericaceae", traits = listOf(nc("leaf", "low"), usda("Slight"))),
            Species(1, "Rhododendron maximum", "great laurel", "Rhododendron", "Ericaceae", traits = listOf(nc("leaf", "low"), usda("Moderate"))),
            Species(2, "Rhododendron arborescens", "sweet azalea", "Rhododendron", "Ericaceae", traits = listOf(nc("leaf", "low"))),
            Species(3, "Taxus cuspidata", "Japanese yew", "Taxus", "Taxaceae", traits = listOf(usda("Moderate"), usda("Severe", cultivar = "Capitata"))),
            Species(4, "Taxus baccata", "English yew", "Taxus", "Taxaceae", traits = listOf(nc("seed", "high"), usda("Moderate"))),
            // invented names: an own cultivar rating, and an own "whole" row, do not cover a species-level rating
            Species(5, "Exempla cultivata", "", "Exempla", "Fabaceae", traits = listOf(ed("seed"), usda("Severe", cultivar = "Alba"))),
            Species(6, "Exempla tota", "", "Exempla", "Fabaceae", traits = listOf(nc("whole", "low"))),
            Species(7, "Exempla rata", "", "Exempla", "Fabaceae", traits = listOf(usda("Moderate"))),
        ))
        val ix = WarningIndex(c)
        fun of(i: Int) = TraitSummary.of(c.species[i], ix)
        fun head(i: Int) = cautionHeadline(listOf(Candidate(c.species[i], 0.5f) to of(i)))
        val az = of(0).congener!!
        assertEquals(listOf("great laurel"), az.broad.map { it.first.displayName })
        assertTrue(az.serious)
        assertEquals("Caution: relative of a poisonous species", head(0))
        assertEquals("Caution: relative of a poisonous species", head(2))           // the same as its congener without a USDA row
        // an own species-level rating at least as severe covers it: no USDA clause, only NC's seed
        val jy = of(3).congener!!
        assertTrue(jy.broad.isEmpty()); assertEquals(listOf("seed"), jy.parts)
        assertEquals("Other Taxus species: seed listed toxic (high)", jy.line)
        assertTrue(of(4).congener == null)                                       // Japanese yew's Moderate: covered by its own
        assertEquals(listOf("Exempla rata"), of(5).congener!!.broad.map { it.first.name })
        assertEquals(listOf("Exempla rata"), of(6).congener!!.broad.map { it.first.name })
        assertEquals("Caution: relative of a poisonous species", head(6))
        // on old catalogs a "whole" row still ends the union (0.7.2): named parts are covered
        assertNull(TraitSummary.of(c.species[6], WarningIndex(Catalog(c.species.filter { it.i != 7 } +
            Species(7, "Exempla rata", "", "Exempla", "Fabaceae", traits = listOf(nc("root", "high")))))).congener)
    }

    /** Review finding 3: when a cultivar's rating raises the severity, the chip says it is a cultivar's. */
    @Test fun aRaisingCultivarRatingIsNamedAsSuch() {
        val c = Catalog(listOf(Species(0, "Lathyrus latifolius", "perennial pea", "Lathyrus", "Fabaceae",
            traits = listOf(cond("fruit"), nc("seed", "low"), usda("Moderate", cultivar = "Lancer")))))
        val t = TraitSummary.of(c.species[0], WarningIndex(c))
        assertTrue(t.raisedByBroad && t.serious)                                  // rule (a): every toxic row of the species counts
        assertEquals("Fruit edible as described · some parts mildly toxic · USDA: moderate for a cultivar (people or livestock)", t.chip)
        assertTrue(t.detail, t.detail.contains("USDA PLANTS rates the cultivar 'Lancer' Moderate for people or livestock"))
        assertEquals(1, WarningIndex(c).warnLevel("Lathyrus", "Fabaceae"))      // NC's seed (low) spreads; the cultivar's Moderate does not
        // a species-level rating at the top severity keeps the plain wording
        val b = Catalog(listOf(Species(0, "Lathyrus latifolius", "perennial pea", "Lathyrus", "Fabaceae",
            traits = listOf(nc("seed", "low"), usda("Moderate"), usda("Moderate", cultivar = "Lancer")))))
        assertEquals("Mildly toxic if eaten (low) · USDA: moderate (people or livestock)", TraitSummary.of(b.species[0], WarningIndex(b)).chip)
    }

    @Test fun anInfraspecificRatingIsWordedAsSuch() {
        val t = of(12)
        assertEquals("Fruit edible · a variety mildly toxic (USDA: people or livestock)", t.chip)
        assertTrue(t.detail.endsWith("USDA PLANTS rates a variety or subspecies of it Slight for people or livestock; part and route not stated"))
        assertEquals(0, idx.warnLevel("Rubus", "Rosaceae"))
    }

    @Test fun carrotFamilyGeneraWarnAtTheFamilyLevel() {
        assertEquals(2, idx.warnLevel("Daucus", "Apiaceae"))                  // its own species are only mildly toxic
        assertEquals(2, idx.warnLevel("Zizia", "Apiaceae"))
        assertEquals(2, idx.warnLevel("Ptilimnium", "Apiaceae"))
        assertEquals(2, idx.warnLevel("Conium", "Apiaceae"))
        // without a serious species in the family, the genus' own mild level stands
        val mild = WarningIndex(Catalog(listOf(Species(0, "Daucus carota", "wild carrot", "Daucus", "Apiaceae", traits = listOf(nc("leaf", "low"))))))
        assertEquals(1, mild.warnLevel("Daucus", "Apiaceae"))
        assertEquals(1, mild.warnLevel("Zizia", "Apiaceae"))
    }

    @Test fun wildCarrotIsARelativeOfThePoisonousHemlocks() {
        val t = of(22)
        val cg = t.congener!!
        assertEquals("Apiaceae", cg.family)
        assertEquals(listOf("water hemlock", "poison hemlock"), cg.familySpecies.map { it.displayName })
        assertEquals(listOf("seed", "root", "stem"), cg.parts)                // what its own rows (leaf, sap) do not list
        assertTrue(cg.serious)
        assertEquals("Other carrot-family species (water hemlock, poison hemlock): seed, root, stem listed toxic (high)", cg.line)
        assertEquals("root, leaf edible as described by the source; leaf, sap listed as toxic to touch and eat (low); " +
            "other carrot-family species (water hemlock, poison hemlock): seed, root, stem listed toxic (high)", t.detail)
        assertEquals("Caution: relative of a poisonous species", headline(22))
        assertEquals("Root, leaf edible as described · some parts mildly toxic", t.chip)   // its own rows still lead the chip
        // an edible-only carrot-family species: the chip names the family
        val z = of(24)
        assertEquals("Flower edible · other carrot-family species toxic", z.chip)
        assertEquals(ChipKind.CAUTION, z.chipKind)
        assertEquals("Caution: relative of a poisonous species", headline(24))
        // species without rows keep the D-045 family relatives; one whose genus relatives are all mild also gets the
        // family's, the hemlocks first (user, 2026-11-30): American wild carrot is a relative of a poisonous species
        val dp = of(23)
        assertTrue(dp.relative && dp.relativeSerious)
        assertEquals("genus or family", dp.relativeLevel)
        assertEquals(listOf("water hemlock", "poison hemlock", "wild carrot"), dp.relatives.map { it.first.displayName })
        assertEquals("Relative of a poisonous species", dp.chip)
        assertTrue(dp.detail, dp.detail.startsWith("no trait data of its own; same genus or family as water hemlock (poisonous if eaten · high) " +
            "and poison hemlock (toxic to touch and eat · high) and 1 more"))
        assertEquals("Caution: relative of a poisonous species", headline(23))
        assertEquals("family", of(25).relativeLevel); assertTrue(of(25).relativeSerious)
        assertEquals(listOf("water hemlock", "poison hemlock", "wild carrot"), of(25).relatives.map { it.first.displayName })
    }

    /** User, 2026-11-30 (carrot family only): an own mild "whole" row no longer hides a more severe row of a related
     *  species, so lovage names the hemlocks; an own named part still covers that part, and other families keep
     *  0.7.2's "whole" rule. */
    @Test fun lovagesMildWholeRowNoLongerHidesTheHemlocks() {
        val c = Catalog(catalog.species + listOf(
            Species(30, "Levisticum officinale", "lovage", "Levisticum", "Apiaceae", traits = listOf(ed("leaf"), nc("whole", "low"))),
            Species(31, "Aethusa cynapium", "fool's parsley", "Aethusa", "Apiaceae", traits = listOf(nc("whole", "high"))),
            Species(32, "Sium suave", "water parsnip", "Sium", "Apiaceae", traits = listOf(nc("root", "low"))),
            Species(33, "Ilex glabra", "inkberry", "Ilex", "Aquifoliaceae", traits = listOf(nc("whole", "low"))),
            Species(34, "Ilex opaca", "American holly", "Ilex", "Aquifoliaceae", traits = listOf(nc("fruit", "high"))),
        ))
        val ix = WarningIndex(c)
        fun t(i: Int) = TraitSummary.of(c.species.first { it.i == i }, ix)
        val lv = t(30).congener!!
        assertTrue(lv.serious)
        assertEquals(listOf("leaf", "seed", "root", "stem", "whole"), lv.parts)          // wild carrot's mild leaf/sap covered
        assertEquals(listOf("fool's parsley", "water hemlock", "poison hemlock"), lv.familySpecies.map { it.displayName })
        assertEquals("Caution: relative of a poisonous species", cautionHeadline(listOf(Candidate(c.species.first { it.i == 30 }, 0.5f) to t(30))))
        assertNull(t(31).congener)                                                     // a "whole" row at least as severe covers
        assertEquals(listOf("leaf", "seed", "stem", "sap", "whole"), t(32).congener!!.parts)  // its own root covers water hemlock's
        assertNull(t(33).congener)                                                     // outside the carrot family: 0.7.2
    }

    /**
     * User decision 4 (2026-11-30): walk mode buzzes from human sources only. The buzz level is the live level from
     * the rows with scope "" (NC State, Clemson, hand rows), carrot-family rule included; the live row keeps USDA.
     */
    @Test fun walkBuzzReadsHumanSourcesOnly() {
        assertEquals(2, idx.warnLevel("Gymnocladus", "Fabaceae")); assertEquals(0, idx.buzzLevel("Gymnocladus", "Fabaceae"))
        assertEquals(2, idx.warnLevel("Fagopyrum", "Polygonaceae")); assertEquals(1, idx.buzzLevel("Fagopyrum", "Polygonaceae"))
        assertEquals(2, idx.buzzLevel("Taxus", "Taxaceae")); assertEquals(2, idx.buzzLevel("Sorghum", "Poaceae"))   // NC high
        assertEquals(2, idx.buzzLevel("Daucus", "Apiaceae")); assertEquals(2, idx.buzzLevel("Ptilimnium", "Apiaceae"))
        assertEquals(0, idx.buzzLevel("Pyrus", "Rosaceae")); assertEquals(0, idx.buzzLevel("Acer", "Sapindaceae"))
        val oaks = Catalog(listOf(
            Species(0, "Quercus alba", "white oak", "Quercus", "Fagaceae", traits = listOf(cond("fruit"), nc("leaf", "low"))),
            Species(1, "Quercus stellata", "post oak", "Quercus", "Fagaceae", traits = listOf(usda("Moderate"))),
            // a carrot family whose serious rating is USDA's alone: the family rule reads the human rows too
            Species(2, "Conium maculatum", "poison hemlock", "Conium", "Apiaceae", traits = listOf(usda("Severe"))),
            Species(3, "Daucus carota", "wild carrot", "Daucus", "Apiaceae", traits = listOf(nc("leaf", "low", 1))),
        ))
        val ix = WarningIndex(oaks)
        assertEquals(2, ix.warnLevel("Quercus", "Fagaceae")); assertEquals(1, ix.buzzLevel("Quercus", "Fagaceae"))
        assertEquals(2, ix.warnLevel("Daucus", "Apiaceae")); assertEquals(1, ix.buzzLevel("Daucus", "Apiaceae"))
        assertEquals(1, ix.buzzLevel("Conium", "Apiaceae")); assertEquals(1, ix.buzzLevel("Zizia", "Apiaceae"))
        // on a catalog without USDA rows (every bundle up to 0.8) the buzz level is the live level
        val old = Catalog(oaks.species.map { s -> s.copy(traits = s.traits.filter { it.scope == "" }) })
        val ox = WarningIndex(old)
        for (g in listOf("Quercus" to "Fagaceae", "Conium" to "Apiaceae", "Daucus" to "Apiaceae", "Zizia" to "Apiaceae"))
            assertEquals(g.first, ox.warnLevel(g.first, g.second), ox.buzzLevel(g.first, g.second))
    }

    @Test fun oldCatalogRowsParseWithTheDefaults() {
        val c = BundleJson.decodeFromString<Catalog>("""{"species":[{"i":0,"name":"Ficus carica","genus":"Ficus","family":"Moraceae",
            "traits":[{"part":"sap","category":"toxic","contact_toxic":1,"ingestion_toxic":0,"severity":"low","source":"NC State"}]}]}""")
        val r = c.species[0].traits[0]
        assertEquals("", r.scope); assertEquals("", r.level); assertEquals("", r.cultivar); assertTrue(r.propagate); assertFalse(r.broadScope)
        val u = BundleJson.decodeFromString<Trait>("""{"part":"unspecified","category":"toxic","ingestion_toxic":1,"severity":"high",
            "scope":"humans_or_livestock","level":"cultivar","cultivar":"Bradford","propagate":false,"future":"x"}""")
        assertTrue(u.broadScope && !u.propagate); assertEquals("Bradford", u.cultivar)
    }

    private companion object {
        const val NC = "NC State Extension Gardener Plant Toolbox"
    }
}
