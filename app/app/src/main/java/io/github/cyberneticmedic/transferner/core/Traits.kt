package io.github.cyberneticmedic.transferner.core

import kotlin.math.max

/**
 * What the cited trait rows say about one species (D-004/D-005/D-027), per part and with the source's
 * severity. Nothing here is inferred: a species with no rows has no data, and absence of a toxic row never
 * means safe. Wording follows the source's emphasis (app 0.3 feedback): a fig, whose sap irritates skin
 * (low) and whose fruit the source calls edible, must not read like dwarf larkspur (poisonous, high).
 *
 * D-051: USDA PLANTS Toxicity rates "humans or livestock" and names no part or route ([Trait.broadScope]). Its rows
 * count like any toxic row for the species itself, and may raise the severity shown (user, 2026-11-30: buckwheat
 * reads high, with the Poison Control button), but they are worded as USDA's rating for people or livestock, never
 * as a statement about eating or touching a part. The human-scoped fields below are what the other rows say.
 */
data class TraitSummary(
    val hasData: Boolean,
    val ingestionToxic: Boolean,
    val contactToxic: Boolean,
    val severity: String,                       // highest severity of ALL toxic rows (D-051: USDA's too): low/moderate/high, or ""
    val toxicParts: List<String>,
    val edibleParts: List<String>,
    val conditionalParts: List<String>,
    val genusLevel: Boolean,                    // some rows come from a genus page, not this species
    val relatives: List<Pair<Species, TraitSummary>> = emptyList(),   // no rows of its own; cited toxic congeners
    val relativeLevel: String = "genus",                                // "family" for the carrot-family rule (D-045)
    val congener: CongenerToxic? = null,        // has rows; toxic parts its cited congeners list and it does not
    /** D-051: the same flags from the rows that speak about people only (every row, on catalogs without USDA rows). */
    val humanIngestion: Boolean = ingestionToxic,
    val humanContact: Boolean = contactToxic,
    val humanSeverity: String = severity,
    val humanToxicParts: List<String> = toxicParts,
    /** D-051: toxic rows rated for people or livestock (USDA PLANTS), species level first. */
    val broad: List<Trait> = emptyList(),
) {
    val toxic get() = ingestionToxic || contactToxic
    val relative get() = !hasData && relatives.isNotEmpty()
    val relativeSerious get() = relative && relatives.any { it.second.serious }
    val needsCaution get() = toxic || conditionalParts.isNotEmpty() || relative || congener != null

    /** Moderate or high, or a toxic row without a stated severity (treated as serious). */
    val serious get() = toxic && severity != "low"
    private val edibleAny get() = edibleParts.isNotEmpty() || conditionalParts.isNotEmpty()

    /** A human-scoped source lists a toxic part. */
    val humanToxic get() = humanIngestion || humanContact
    /** Toxic only by a people-or-livestock rating (D-051): no part, route or human claim may be shown. */
    val broadOnly get() = toxic && !humanToxic && broad.isNotEmpty()
    /** The people-or-livestock rating is more severe than every human-scoped row: it raised the severity. */
    val raisedByBroad get() = humanToxic && broad.isNotEmpty() && sevRank(severity) > sevRank(humanSeverity)

    private fun parts(ps: List<String>, max: Int = 2): String {
        val named = ps.filter { it != "unspecified" && it != "whole" }
        if (named.isEmpty() || ps.contains("whole")) return "all parts"
        return named.take(max).joinToString(", ") + if (named.size > max) " +${named.size - max}" else ""
    }

    private val edibleDesc: String
        get() {
            val all = (edibleParts + conditionalParts).distinct()
            val named = all.filter { it != "unspecified" }
            val what = if (named.isEmpty()) "Edible" else named.take(2).joinToString(", ").replaceFirstChar { it.uppercase() } + " edible"
            return if (conditionalParts.isNotEmpty()) "$what as described" else what
        }

    /** The route the human-scoped rows state (USDA states none). */
    private val route: String
        get() = when {
            humanContact && humanIngestion -> "touch and eat"
            humanContact -> "touch"
            else -> "eat"
        }

    /** Short label for a result row. */
    val chip: String
        get() = when {
            broad.isEmpty() || relative || !hasData -> baseChip
            broadOnly -> broadChip
            !humanToxic -> baseChip
            // the human-scoped wording, then USDA's higher rating (D-051, user decision 1); a rating for one cultivar
            // or variety says so, so it never reads as USDA rating the whole species
            raisedByBroad -> human().baseChip + " · ${broadSource()}: ${severity.ifBlank { "severity not stated" }}" +
                (if (broadNoun.isEmpty()) "" else " for a $broadNoun") + " (people or livestock)"
            else -> human().baseChip
        }

    /** The people-or-livestock ratings at the species' highest severity: the ones that set it. */
    private val topBroad: List<Trait>
        get() = broad.filter { sevRank(it.severity) == sevRank(severity) }.ifEmpty { broad }

    /** "" when one of [topBroad] rates the species itself, else "cultivar" or "variety". */
    private val broadNoun: String
        get() = when {
            topBroad.any { it.speciesLevel } -> ""
            topBroad.all { it.level == "cultivar" } -> "cultivar"
            else -> "variety"
        }

    /** The 0.7.2 chip, on this summary's flags. */
    private val baseChip: String
        get() = when {
            relative -> if (relativeSerious) "Relative of a poisonous species" else "Relative of a mildly toxic species"
            !hasData -> "No trait data"
            serious && contactToxic -> "Toxic to $route · ${severity.ifBlank { "severity not stated" }}"
            serious -> "Poisonous if eaten · ${severity.ifBlank { "severity not stated" }}"
            toxic && edibleAny -> "$edibleDesc · some parts mildly toxic"
            contactToxic -> "Mild skin irritant (low)"
            toxic -> "Mildly toxic if eaten (low)"
            congener != null && edibleAny -> "$edibleDesc · other ${congener.group} species toxic"
            congener != null -> "Other ${congener.group} species toxic"
            conditionalParts.isNotEmpty() -> "Edible only with conditions"
            edibleParts.any { it != "unspecified" } -> "Edible part listed: " + edibleParts.filter { it != "unspecified" }.joinToString(", ")
            edibleParts.isNotEmpty() -> "Edible · part not stated"
            else -> "Listed, no edible or toxic part"
        }

    /** Toxic only by USDA: "Toxic (USDA: people or livestock) · high"; no part, no route. */
    private val broadChip: String
        get() {
            val tag = "(${broadSource()}: people or livestock)"
            val noun = broadNoun
            return when {
                serious -> "Toxic ${if (noun.isEmpty()) "" else "$noun "}$tag · ${severity.ifBlank { "severity not stated" }}"
                edibleAny -> "$edibleDesc · ${if (noun.isEmpty()) "" else "a $noun "}mildly toxic $tag"
                noun.isEmpty() -> "Mildly toxic $tag"
                else -> "${noun.replaceFirstChar { it.uppercase() }} mildly toxic $tag"
            }
        }

    /** One line for the caution banner: what the source says, part by part. */
    val detail: String
        get() = if (relative) "no trait data of its own; same $relativeLevel as " + relatives.take(2).joinToString(" and ") { (sp, t) ->
            "${sp.displayName} (${t.chip.lowerFirst()})" } + if (relatives.size > 2) " and ${relatives.size - 2} more" else ""
        else buildList {
            if (edibleAny) add(edibleDesc.replaceFirstChar { it.lowercase() } + if (conditionalParts.isNotEmpty()) " by the source" else "")
            if (humanToxic) add("${parts(humanToxicParts, 3)} listed as toxic to $route (${humanSeverity.ifBlank { "severity not stated" }})")
            addAll(broadLines)
            congener?.let { add(it.line.replaceFirstChar { c -> c.lowercase() }) }
        }.joinToString("; ")

    /** D-051 wording (e): each USDA rating as its own line, with its scope and what it does not state. */
    val broadLines: List<String>
        get() = broad.map { r ->
            val src = r.source.ifBlank { "USDA PLANTS" }
            val word = usdaWord(r.severity)
            when (r.level) {
                "cultivar" -> "$src rates the cultivar ${if (r.cultivar.isBlank()) "" else "'${r.cultivar}' "}$word for people or livestock; part and route not stated"
                "infraspecific" -> "$src rates a variety or subspecies of it $word for people or livestock; part and route not stated"
                else -> "$src: toxic to people or livestock, $word; part and route not stated"
            }
        }

    private fun broadSource(): String = broad.firstOrNull()?.source.orEmpty().let { if (it.isBlank() || it.contains("USDA")) "USDA" else it }

    /** The human-scoped rows' view: what the chip said before USDA rows existed. */
    private fun human() = copy(ingestionToxic = humanIngestion, contactToxic = humanContact, severity = humanSeverity,
        toxicParts = humanToxicParts, broad = emptyList())

    val chipKind: ChipKind
        get() = when {
            !hasData -> ChipKind.NONE
            needsCaution -> ChipKind.CAUTION
            edibleParts.isNotEmpty() -> ChipKind.EDIBLE
            else -> ChipKind.NONE
        }

    companion object {
        private val order = listOf("low", "moderate", "high")
        private val partOrder = listOf("leaf", "flower", "fruit", "seed", "root", "stem", "bark", "sap", "whole")

        /** low 0, moderate 1, high 2; unstated (or an unknown word) 3, as it is treated as serious. */
        fun sevRank(s: String) = order.indexOf(s.lowercase()).let { if (it < 0) order.size else it }

        /** USDA's own word for a mapped severity (Slight/Moderate/Severe -> low/moderate/high, D-051). */
        fun usdaWord(s: String) = when (s.lowercase()) {
            "low" -> "Slight"
            "moderate" -> "Moderate"
            "high" -> "Severe"
            else -> "severity not stated"
        }

        /**
         * With [index], a species without rows of its own gets its cited toxic congeners as relatives (D-038), and a
         * species with rows gets the genus union (audit capture_lookalike_resolution-3): the toxic parts its genus'
         * other cited species list and its own rows do not. Half the dangerous edible/toxic confusions on regional
         * test stay inside a genus, and a congener's thinner rows read as edible-only: Prunus mexicana has only
         * the NC State genus page, which states no poison, while P. americana lists leaf, seed and stem.
         * D-051: relatives and the union read only rows that spread ([Trait.propagate]); in the carrot family the
         * union also covers the family's cited toxic species, so wild carrot names poison and water hemlock.
         */
        fun of(s: Species, index: WarningIndex? = null): TraitSummary {
            val t = own(s)
            if (index == null) return t
            if (!t.hasData) {
                val rel = index.relativesOf(s)
                val inGenus = rel.any { it.first.genus == s.genus }
                val outside = rel.any { it.first.genus != s.genus }
                // D-051: a carrot-family species whose congeners are only mildly toxic also has the family's relatives
                return t.copy(relatives = rel, relativeLevel = when {
                    inGenus && outside -> "genus or family"
                    outside -> "family"
                    else -> "genus"
                })
            }
            return t.copy(congener = congenerToxic(s, t, index))
        }

        private fun congenerToxic(s: Species, t: TraitSummary, index: WarningIndex): CongenerToxic? {
            // other species of the genus, and in the carrot family those of the family (D-051 c); a name twin
            // (D-044) carries the same rows, so it adds nothing
            val family = if (s.family in WarningIndex.RISKY_FAMILIES)
                index.toxicInFamily(s.family).map { it.first }.filter { it.genus != s.genus } else emptyList()
            val others = (index.toxicIn(s.genus).map { it.first } + family).filter { it.i != s.i && it.name != s.name }
            // D-051 (b): only rows that spread; a USDA Slight or cultivar-only rating stays with its own species
            val rows = others.flatMap { sp -> sp.traits.filter { it.category == "toxic" && it.propagate && !covers(s, t, it) }.map { sp to it } }
            if (rows.isEmpty()) return null
            val outside = rows.filter { it.first.genus != s.genus }
            val human = rows.filter { !it.second.broadScope }
            return CongenerToxic(
                genus = s.genus,
                parts = sortParts(rows.map { it.second.part }),
                // the highest severity of those rows; one without a stated severity ranks as serious, as in own()
                severity = maxSeverity(rows.map { it.second }),
                species = rows.map { it.first }.distinct(),
                family = if (outside.isEmpty()) "" else s.family,
                // the family's species to name, most severe first (poison and water hemlock before the mild ones)
                familySpecies = outside.groupBy { it.first.i }.values
                    .sortedByDescending { g -> g.maxOf { sevRank(it.second.severity) } }.map { it.first().first },
                // D-051 (e): the human-scoped rows and the people-or-livestock ratings are worded apart
                humanParts = sortParts(human.map { it.second.part }),
                humanSeverity = maxSeverity(human.map { it.second }),
                broad = rows.filter { it.second.broadScope },
            )
        }

        private fun sortParts(ps: List<String>) = ps.distinct().sortedBy { p -> partOrder.indexOf(p).let { if (it < 0) partOrder.size else it } }

        /**
         * Whether the species' own rows already cover a congener's toxic row [r], so the union leaves it out. A part
         * its own rows list covers that part, and "whole" covers every part (0.7.2). D-051: USDA's "unspecified"
         * names no part, so it covers only by severity: an own rating of the species itself with no part stated,
         * or an own "whole" row, at least as severe. Otherwise a USDA Slight row of its own (which spreads nowhere)
         * hid a congener's spreading Moderate: Rhododendron canescens lost what R. arborescens shows.
         * In the carrot family (user, 2026-11-30) an own "whole" row covers only rows it is at least as severe as,
         * so lovage's own mild "whole" row no longer hides poison and water hemlock; a named part it lists still
         * covers that part, as everywhere. Other families keep 0.7.2's "whole" rule.
         */
        private fun covers(s: Species, t: TraitSummary, r: Trait): Boolean {
            fun ownAtLeast(parts: Set<String>) = s.traits.any { it.category == "toxic" && it.part in parts && it.speciesLevel &&
                sevRank(it.severity) >= sevRank(r.severity) }
            if (r.part == "unspecified") return ownAtLeast(setOf("unspecified", "whole"))
            if (s.family in WarningIndex.RISKY_FAMILIES) return (r.part != "whole" && r.part in t.toxicParts) || ownAtLeast(setOf("whole"))
            return "whole" in t.toxicParts || r.part in t.toxicParts
        }

        private fun maxSeverity(rows: List<Trait>): String {
            // A toxic row's severity; the source's "Medium" is stored as "moderate". Unknown ranks as serious.
            val sevs = rows.map { it.severity.lowercase() }
            return when {
                sevs.isEmpty() -> ""
                sevs.any { it !in order } -> ""
                else -> sevs.maxBy { order.indexOf(it) }
            }
        }

        private fun own(s: Species): TraitSummary {
            val t = s.traits
            val toxic = t.filter { it.category == "toxic" }
            val human = toxic.filter { !it.broadScope }
            return TraitSummary(
                hasData = t.isNotEmpty(),
                ingestionToxic = toxic.any { it.ingestionToxic == 1 },
                contactToxic = toxic.any { it.contactToxic == 1 },
                severity = maxSeverity(toxic),
                toxicParts = toxic.map { it.part }.distinct(),
                edibleParts = t.filter { it.category == "edible" }.map { it.part }.distinct(),
                conditionalParts = t.filter { it.category == "conditional" }.map { it.part }.distinct(),
                genusLevel = t.any { it.genusLevel },
                humanIngestion = human.any { it.ingestionToxic == 1 },
                humanContact = human.any { it.contactToxic == 1 },
                humanSeverity = maxSeverity(human),
                humanToxicParts = human.map { it.part }.distinct(),
                broad = toxic.filter { it.broadScope }
                    .distinctBy { Triple(it.level, it.cultivar, it.severity.lowercase()) }
                    .sortedWith(compareBy<Trait> { if (it.level.isBlank() || it.level == "species") 0 else 1 }.thenByDescending { sevRank(it.severity) }),
            )
        }
    }
}

enum class ChipKind { EDIBLE, CAUTION, NONE }

/** Lower-case the first character only ("Toxic (USDA: ...)" -> "toxic (USDA: ...)"). */
fun String.lowerFirst() = replaceFirstChar { it.lowercase() }

/**
 * Toxic parts that cited OTHER species of the genus list and this species' own rows do not (genus union, audit
 * capture_lookalike_resolution-3). It is what the source says about the congeners, never a claim about this
 * species, and it only ever adds caution: a part missing from both still means "no listing", not safe.
 * D-051: in the carrot family the family's cited toxic species count too ([family], [familySpecies] named).
 */
data class CongenerToxic(
    val genus: String,
    val parts: List<String>,
    val severity: String,
    val species: List<Species>,
    /** The risky family when species outside the genus contribute (D-051 c), else "". */
    val family: String = "",
    val familySpecies: List<Species> = emptyList(),
    /** D-051: the parts and highest severity of the rows that speak about people ([parts] and [severity] count every
     *  row); on catalogs without USDA rows they are the same. */
    val humanParts: List<String> = parts,
    val humanSeverity: String = severity,
    /** D-051: the contributing people-or-livestock ratings (USDA PLANTS), with their species. */
    val broad: List<Pair<Species, Trait>> = emptyList(),
) {
    /** Moderate, high, or unstated (treated as serious, as for a species' own rows), over every contributing row. */
    val serious get() = severity != "low"

    /** Every contributing row is a people-or-livestock rating (USDA). */
    val broadOnly get() = humanParts.isEmpty() && broad.isNotEmpty()

    /** Who the chip names: the genus, or "carrot-family". */
    val group get() = if (family.isBlank()) genus else WarningIndex.familyLabel(family)

    /**
     * "Other Prunus species: leaf, seed, stem listed toxic (high)". D-051 (e): the human-scoped parts carry the
     * human-scoped severity, and a USDA rating gets its own clause, so "all parts (moderate)" never takes its
     * severity from a rating that names no part: "Other Quercus species: all parts listed toxic (low), and USDA
     * PLANTS rates Post Oak Moderate for people or livestock (part and route not stated)".
     */
    val line: String
        get() {
            val who = if (family.isBlank()) "Other $genus species" else "Other ${WarningIndex.familyLabel(family)} species (" +
                familySpecies.take(2).joinToString(", ") { it.displayName } + (if (familySpecies.size > 2) " +${familySpecies.size - 2}" else "") + ")"
            val clauses = buildList {
                if (humanParts.isNotEmpty()) {
                    val sev = humanSeverity.ifBlank { "severity not stated" }
                    val named = humanParts.filter { it != "unspecified" }
                    add(when {
                        "whole" in humanParts -> "all parts listed toxic ($sev)"
                        named.isEmpty() -> "listed toxic, part not stated ($sev)"
                        else -> named.take(4).joinToString(", ") + (if (named.size > 4) " +${named.size - 4}" else "") +
                            " listed toxic" + (if ("unspecified" in humanParts) ", plus a part not stated" else "") + " ($sev)"
                    })
                }
                broadClause?.let { add(it) }
            }
            return "$who: " + clauses.joinToString(", and ")
        }

    /** "USDA PLANTS rates Post Oak Moderate for people or livestock (part and route not stated)", or null. */
    val broadClause: String?
        get() {
            if (broad.isEmpty()) return null
            val src = broad.first().second.source.ifBlank { "USDA PLANTS" }
            // one entry per species, its most severe rating first
            val rated = broad.groupBy { it.first.i }.values
                .map { g -> g.maxBy { TraitSummary.sevRank(it.second.severity) } }
                .sortedByDescending { TraitSummary.sevRank(it.second.severity) }
            val named = rated.take(2).joinToString(" and ") { (sp, r) ->
                val who = when (r.level) {
                    "cultivar" -> "the cultivar ${if (r.cultivar.isBlank()) "" else "'${r.cultivar}' "}of ${sp.displayName}"
                    "infraspecific" -> "a variety of ${sp.displayName}"
                    else -> sp.displayName
                }
                "$who ${TraitSummary.usdaWord(r.severity)}"
            }
            return "$src rates $named" + (if (rated.size > 2) " (+${rated.size - 2} more)" else "") +
                " for people or livestock (part and route not stated)"
        }

    /** The species page's explanation under [line]; it names USDA's scope whenever a USDA rating contributes. */
    val note: String
        get() {
            val same = if (family.isBlank()) "genus" else "genus or family"
            val src = broad.firstOrNull()?.second?.source?.ifBlank { null } ?: "USDA PLANTS"
            return when {
                broadOnly -> "$src rates other species of the same $same as toxic to people or livestock, without naming a part " +
                    "or a route. This species' own listing does not include that rating, which does not mean it is safe. Treat it with the same care."
                broad.isNotEmpty() -> "The source lists these parts as toxic for other species of the same $same, and $src rates some of " +
                    "them as toxic to people or livestock without naming a part or a route. This species' own listing does not cover " +
                    "them, which does not mean they are safe. Treat them with the same care."
                else -> "The source lists these parts as toxic for other species of the same $same. This species' own listing does " +
                    "not cover them, which does not mean they are safe. Treat them with the same care."
            }
        }
}

/**
 * Cited toxic species per genus, from the catalog (D-038 warning flags; false positives over false negatives).
 * Live: a genus is flagged when it holds any cited toxic species. Capture: a species without trait rows is a
 * "relative" when its genus holds one. D-051 (b): only rows that spread ([Trait.propagate]) count here; a USDA
 * Slight or cultivar-only rating flags its own species (banner, chip) and nothing else.
 */
class WarningIndex(catalog: Catalog) {
    private val toxic = catalog.species.map { it to TraitSummary.of(spreading(it)) }.filter { it.second.toxic }
        .sortedWith(compareByDescending<Pair<Species, TraitSummary>> { it.second.serious }.thenBy { it.first.name })
    private val byGenus: Map<String, List<Pair<Species, TraitSummary>>> = toxic.groupBy { it.first.genus }
    private val byFamily: Map<String, List<Pair<Species, TraitSummary>>> =
        toxic.filter { it.first.family in RISKY_FAMILIES }.groupBy { it.first.family }
    /** D-051, user decision 4: the same from the human-scoped rows only (scope "": NC State, Clemson HGIC, hand rows),
     *  for the walk-mode buzz ([buzzLevel]). */
    private val human = catalog.species.map { it to TraitSummary.of(humanSpreading(it)) }.filter { it.second.toxic }
    private val humanByGenus: Map<String, List<Pair<Species, TraitSummary>>> = human.groupBy { it.first.genus }
    private val humanByFamily: Map<String, List<Pair<Species, TraitSummary>>> =
        human.filter { it.first.family in RISKY_FAMILIES }.groupBy { it.first.family }

    fun toxicIn(genus: String): List<Pair<Species, TraitSummary>> = byGenus[genus].orEmpty()
    /** The cited toxic species of a risky family (empty for other families). */
    fun toxicInFamily(family: String): List<Pair<Species, TraitSummary>> = byFamily[family].orEmpty()
    fun genusToxic(genus: String) = byGenus.containsKey(genus)
    /** "Serious" = a moderate, high or unstated severity, by any route (D-036: a low-severity contact irritant such
     *  as fig or mulberry sap is mild, at the user's request; poison ivy is serious by its high severity). D-038's
     *  text also counted every contact-toxic row; D-045 records that D-036's rule is the one in force. */
    fun genusSerious(genus: String) = byGenus[genus]?.any { it.second.serious } == true

    /**
     * Relatives of a species with no rows of its own: its genus' cited toxic species, or, in a family where the
     * deadly look-alikes are (carrot family: poison and water hemlock), that family's cited toxic species
     * (D-045). Ptilimnium had borrowed Ammi majus's rows through a homonym; without them it must not read as
     * unflagged in the family where foraging mistakes kill. D-051 (user, 2026-11-30): in that family a species
     * whose genus relatives are all mildly toxic also gets the family's, the serious ones first, so American wild
     * carrot (Daucus pusillus) reads "relative of a poisonous species" and names the hemlocks, not only wild
     * carrot's mild leaf.
     */
    fun relativesOf(s: Species): List<Pair<Species, TraitSummary>> {
        val g = toxicIn(s.genus).filter { it.first.i != s.i }
        if (s.family !in RISKY_FAMILIES || g.any { it.second.serious }) return g
        val seen = g.mapTo(HashSet()) { it.first.i }
        val f = byFamily[s.family].orEmpty().filter { it.first.i != s.i && it.first.i !in seen }
        // a stable sort: without genus relatives this is D-045's family list in its own order
        return (g + f).sortedBy { if (it.second.serious) 0 else 1 }
    }

    /** Live warning level of a detector genus: 2 serious, 1 mild, 0 none. In a risky family it is at least the
     *  family's level (D-051 c): Daucus, whose own cited species are only mildly toxic, warns like hemlock. */
    fun warnLevel(genus: String, family: String): Int = level(byGenus[genus], byFamily, family)

    /**
     * Walk-mode buzz level of a detector genus (D-051, user decision 4: "walk-mode buzz from human sources only"):
     * [warnLevel] computed from the human-scoped rows alone, the carrot-family rule included, so the long buzz
     * fires for genera whose serious level a human-scoped source states. A USDA people-or-livestock rating raises
     * the live row ([warnLevel]: oaks read "Possibly poisonous" via post oak) but never makes the phone buzz.
     */
    fun buzzLevel(genus: String, family: String): Int = level(humanByGenus[genus], humanByFamily, family)

    private fun level(g: List<Pair<Species, TraitSummary>>?, fam: Map<String, List<Pair<Species, TraitSummary>>>, family: String): Int {
        fun of(xs: List<Pair<Species, TraitSummary>>) = when {
            xs.any { it.second.serious } -> 2
            xs.isNotEmpty() -> 1
            else -> 0
        }
        val gl = of(g.orEmpty())
        if (family !in RISKY_FAMILIES) return gl
        return max(gl, of(fam[family].orEmpty()))
    }

    companion object {
        /** Capture: flag cited-toxic or relative species from this probability anywhere in the 4,411, not only
         *  in the top 5 (regional val misses 0.44% -> 0.17%, false alarms 27% -> 36%; test 0.70% -> 0.18%). */
        const val CAPTURE_MIN_P = 0.005f
        /** Live: flag a toxic genus from this whole-frame probability (regional val misses 5.5%, false alarms 37%). */
        const val LIVE_MIN_P = 0.02f
        /** Families flagged as a whole (D-045, D-051 c): the carrot family holds poison hemlock and water hemlock,
         *  the classic fatal look-alikes of wild carrot, parsnip and other edibles. */
        val RISKY_FAMILIES = setOf("Apiaceae")
        private val FAMILY_LABELS = mapOf("Apiaceae" to "carrot-family")

        fun familyLabel(family: String) = FAMILY_LABELS[family] ?: family

        /** The rows that spread to relatives, the genus union and the live level (D-051 b). */
        private fun spreading(s: Species) = if (s.traits.all { it.propagate }) s else s.copy(traits = s.traits.filter { it.propagate })

        /** The spreading rows of the human-scoped sources (scope ""), for [buzzLevel]. */
        private fun humanSpreading(s: Species) = s.traits.filter { it.propagate && it.scope == "" }
            .let { if (it.size == s.traits.size) s else s.copy(traits = it) }
    }
}

/** D-013 + D-038: a caution sign when any shown candidate is toxic, conditional or a toxic species' relative. */
fun cautionCandidates(top: List<Candidate>, index: WarningIndex? = null): List<Pair<Candidate, TraitSummary>> =
    top.map { it to TraitSummary.of(it.species, index) }.filter { it.second.needsCaution }

/**
 * Banner headline: cited serious toxicity first, then relatives of poisonous species, mild, relatives of mild,
 * conditions. A species with rows whose congeners list more toxic parts (genus union) counts as a relative too.
 */
fun cautionHeadline(c: List<Pair<Candidate, TraitSummary>>): String = when {
    c.any { it.second.serious } -> "Caution: a poisonous candidate"
    c.any { it.second.relativeSerious || it.second.congener?.serious == true } -> "Caution: relative of a poisonous species"
    // D-051: a mild USDA-only rating names no part
    c.any { it.second.toxic } -> if (c.filter { it.second.toxic }.all { it.second.broadOnly })
        "Caution: rated mildly toxic for people or livestock" else "Caution: some parts listed as mildly toxic"
    c.any { it.second.relative || it.second.congener != null } -> "Caution: relative of a mildly toxic species"
    else -> "Caution: edible only with conditions"
}
