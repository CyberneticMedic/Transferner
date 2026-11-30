# Trait sources (edibility / toxicity / utility)

Every row in `species_traits.csv` must cite a `source_url`. Reputable sources, in priority order:

1. USDA PLANTS Database (plants.usda.gov): accepted names, characteristics, Plant Guides
2. FDA Poisonous Plant Database (PLANTOX)
3. NC State Extension Plant Toolbox: "Causes Contact Dermatitis", poison severity, symptoms
4. Clemson Cooperative Extension / Home & Garden Information Center (HGIC)
5. UGA Extension, UT Extension
6. Peer-reviewed literature / poison-center publications for look-alike confusions

Conflict rule: if sources disagree on toxicity, the **more toxic** label wins. Every source's rows are kept (the
app takes the highest severity over a species' toxic rows), an edible claim on a species that any source lists
as toxic is shown as `conditional` with a note naming that source (in the derived column `category_effective`;
the row's `category` keeps what its source states), and every disagreement with NC State is listed in
`results/tables/trait_conflicts.csv` (D-051). A missing row, or a source's "none", never means safe.
`traits_build` stops instead of writing when a source's toxic rows would fall (or the USDA input is missing while
the table has USDA rows), and the bundle build stops when the new catalog would weaken any warning against the
published bundle (`bundle.py --monotone-check`; D-051 (d)).

## In use

| Source | Rows | Built by |
|---|---|---|
| NC State Extension Gardener Plant Toolbox | `auto:traits_ncsu` | `data/traits_ncsu.py` -> `data/traits_build.py` (D-027, D-045) |
| Hand-curated warning rows (audit 2026-11-24) | `hand:audit-20261124` | kept by `traits_build` |
| USDA PLANTS, Toxicity characteristic | `auto:traits_usda` | `data/traits_usda.py` -> `traits_build` (D-051) |
| Clemson HGIC factsheets, hand-curated | `hand:clemson-hgic-<date>` | `data/traits/clemson_curated.csv` -> `traits_build` (D-051) |

FDA PLANTOX is gone (404, D-027). UGA and UT Extension have not been probed.

### USDA PLANTS (D-051)

- **Citation** (USDA's required form): USDA, NRCS. 2026. The PLANTS Database (http://plants.usda.gov, 30 November
  2026). National Plant Data Team, Greensboro, NC USA. Each row cites the species' own characteristics page,
  `https://plants.usda.gov/plant-profile/<SYMBOL>/characteristics`, with the guarded symbol of
  `growth_habit.csv` (tested in `tests/test_traits_sources.py`), and the date the response was fetched.
- **Terms:** the PLANTS Help Document says the data are "not copyrighted and free for any use". Neither
  plants.usda.gov nor plantsservices.sc.egov.usda.gov has a robots.txt (checked 2026-11-29). The JSON endpoints
  (`PlantCharacteristics/{id}`, `characteristicSearchResults`, `characteristicSearchFilterResults`, `PlantSearch`,
  `PlantProfile`) are the ones the PLANTS web app itself calls. Requests: at most one per 1.1 s, User-Agent
  `transferner-research/0.1`, retries with backoff, a cap of 1,200 network requests, every response cached under
  `$TRANSFERNER_DATA/raw/usda_plants/` (log: `requests.tsv`).
- **What the field means:** Toxicity is "the relative toxicity of the plant to either humans or livestock", None /
  Slight / Moderate / Severe, one of the Conservation Plant Characteristics that USDA calls "best viewed as
  approximations". It names no part and no route.
- **Mapping:** Slight / Moderate / Severe -> `toxic` row, severity low / moderate / high, part `unspecified`,
  `ingestion_toxic` 1, `contact_toxic` 0, `scope` = `humans_or_livestock`, conditions quoting the field, e.g.
  "USDA PLANTS Toxicity: Severe (people or livestock; part and route not stated)". The app words these rows as
  USDA's rating for people or livestock, with part and route not stated. By the user's decision (D-051) a USDA
  rating may raise a species' severity, e.g. buckwheat to high.
- **None** never gives a row, never lowers another source's row and never reads as safe (USDA rates mountain
  laurel, nandina and Virginia creeper None; poison ivy and the hemlocks have no record at all).
- **Matching:** by USDA profile, never by bare name. A rating record belongs to the label species it names (its
  `SynonymName`, else the profile's accepted name); a record naming another label species is not used for this one
  (`raw/usda_plants/rejected.csv`). The 120 cultivated perennials are matched with growth_habit's rules and
  `synonym_guard` (`raw/usda_plants/perennial_matches.csv`). For them a misapplied name never matches (USDA lists
  "Cestrum parqui auct. non L'Hér.", which is Cestrum nocturnum, beside the real C. parqui), and a profile whose
  accepted name is another label species is rejected (Brugmansia arborea is not matched to B. ×candida).
- **Cultivars and subtaxa:** a cultivar rating (`level` = `cultivar`, `cultivar` = its name) gets its own row only
  when it is more toxic than the species-level rating; Pyrus calleryana's only rating is Severe for 'Bradford'. A
  var./ssp. rating is used only when the species has no species-level rating and the subtaxon is the autonym
  (`level` = `infraspecific`, citing the subtaxon's own page); other subtaxa are different plants (western blue
  elderberry, Sambucus nigra ssp. cerulea) and are only logged (`raw/usda_plants/infraspecific.csv`, and as
  `usda_subtaxon_not_used` in `results/tables/trait_conflicts.csv`).
- **Spreading (`propagate`):** only a species-level Moderate or Severe rating counts for relatives, the congener
  union and the live genus warning. Slight, cultivar-only and infraspecific-only ratings flag their own species
  only (Slight is mostly a livestock rating on raspberry, red maple, clovers; spreading the Bradford rating would
  flag every pear).
- **Not used:** Palatable Human (it names no part and is "Yes" for black cherry and chokecherry, which USDA rates
  Severe) and the Plant Guides' warning paragraphs.

### Clemson HGIC (D-051)

- **Robots and terms (checked 2026-11-30):** `https://hgic.clemson.edu/robots.txt` is `User-agent: Googlebot` /
  `Disallow:` (empty), so it restricts nothing. Factsheets carry "Copyright © 2026 Clemson University" and the
  Extension's non-discrimination and no-endorsement notice; no terms-of-use or reuse page is linked from a
  factsheet or from /about-us/, and nothing forbids automated access. Because the text is copyrighted, the layer
  ships **facts and a link only, no quoted sentences** (D-019). 6 requests on 2026-11-30 (UA
  `transferner-research/0.1`, >= 2 s apart, cached under `$TRANSFERNER_DATA/raw/clemson_hgic/`); the D-051 probe's
  cache (`raw/traits_probe/clemson/`) was reused for the rest.
- **Curation rules** (`data/traits/clemson_curated.csv`, one row per fact, with the factsheet link):
  - Only a fact NC State's rows do not already state: a new species, part, route (contact) or category.
  - The factsheet must name the species itself (botanical name); a sentence from a factsheet about many plants
    is never attributed to a species it does not name ("Poisonous berries are found on hollies, yews,
    mistletoe" names no species; the dogwood factsheet's edible fruit is Cornus kousa's, not C. florida's).
  - Skipped: pet-only (Easter lily "highly toxic to cats"), wildlife (nandina and cedar waxwings, deer-resistant),
    negative ("not poisonous"), medicinal-dose ("excessive doses of the bark decoctions") and genus-wide statements.
  - Severity only from explicit words (very/extremely/highly -> high; mildly/slightly -> low); otherwise left
    unstated, which the app ranks as serious.
  - `status`: `use`, or `held: <reason>`. A fact with no stated severity on a species whose cited severity is
    stated is held: the app shows one severity per species, and an unstated row would replace NC State's "high"
    with "severity not stated" (bloodroot's caustic sap, Carolina jessamine's sap, Chinese tallow's sap and
    seeds). Held rows are listed in `results/tables/trait_conflicts.csv` (`clemson_held`) for the user's call.

## Column semantics
- `part`: whole | leaf | stem | root | flower | fruit | seed | sap | shoot | bark | unspecified (the source names
  no part; USDA PLANTS rows)
- `category`: edible | utility | toxic | conditional, as the cited source states it (NC State's own page with both
  an edible use and a poison section gives `conditional`, D-027). One row per (species, part, category, source);
  a species may have several rows (multi-label, D-004).
- `category_effective` (D-051, derived by `traits_build` on every run): the category the app is given. It equals
  `category` except that an edible row of a species another cited source lists as toxic is `conditional`.
- `contact_toxic`, `ingestion_toxic`: 0/1, independent flags.
- `ingestion_severity`: low | moderate | high, or empty when the source states none (the app ranks that as
  serious). NC State's Low/Medium/High; USDA's Slight/Moderate/Severe.
- `conditions`: free text for conditional rows (preparation, growth stage, ripeness); USDA rows quote the field.
- `scope` (D-051): empty = the source speaks about people; `humans_or_livestock` = USDA PLANTS.
- `level` (D-051): empty = the species; `cultivar` or `infraspecific` = the rating is for a cultivar or a subtaxon.
- `cultivar` (D-051): the cultivar's name when `level` is `cultivar`.
- `propagate` (D-051): True when the row may make relatives, enter the congener union and raise the live genus
  level; False for USDA Slight, cultivar-only and infraspecific-only ratings. Every toxic row flags its own species.
