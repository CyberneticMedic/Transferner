"""Phase C: build data/traits/species_traits.csv from cited sources, plus a coverage report.

  python -m transferner.data.traits_build      # after `traits_ncsu fetch` and `traits_ncsu parse`

Rows written here carry curator `auto:<source>` and are regenerated on every run; rows with any
other curator (hand-curated) are kept untouched, and replace the automatic edible/conditional rows
of the same species and page (automatic toxic rows always stay). Nothing is inferred beyond what
the source page states (D-005, OVERNIGHT.md hard rule):

NC State Extension Gardener Plant Toolbox
  toxic        page has a "Poisonous to Humans" section -> one row per listed Poison Part
               (no parts listed -> part `whole`), ingestion_toxic = 1, ingestion_severity from
               Poison Severity (Low/Medium/High -> low/moderate/high), contact_toxic = 1 when
               "Causes Contact Dermatitis: Yes".
  edible       Plant Type "Edible" or an "#edible ..." tag -> one row per edible part: the parts the
               Edibility text names as eaten (text_parts; audit 2026-11-24), else the tagged parts,
               else `unspecified`; conditions = the page's Edibility text.
  conditional  the same edible rows when the page ALSO has a poison section: the source
               itself says both, so the edible claim is downgraded (more toxic wins).
  genus pages  a species with no page of its own takes its genus page (level=genus): toxic
               rows apply as stated (conservative), edible rows always become conditional,
               and notes say the species was not individually assessed.
Absence of a toxic row never means "safe": coverage is reported, not assumed.

USDA PLANTS (D-051; traits_usda.py, after `traits_usda fetch` and `traits_usda parse`)
  toxic        the Toxicity characteristic, keyed by the guarded USDA profile: Slight/Moderate/Severe ->
               low/moderate/high, part `unspecified`, ingestion_toxic 1, contact_toxic 0, scope humans_or_livestock
               (USDA rates "humans or livestock" and names no part or route), conditions quoting the field.
               "None" gives no row and never lowers another source. level/cultivar mark cultivar and autonym
               ratings; propagate is True only for a species-level Moderate or Severe rating.
Clemson HGIC (D-051; data/traits/clemson_curated.csv, hand-curated, facts and a link, no quoted sentences)
  rows as curated: only facts NC State does not state (a new part, route or species), severity only from
  explicit words. Re-read on every run (the curated CSV is the source; its rows are not kept from the old table).
  Rows whose status is not "use" (held: an unstated severity that would hide a stated one) are only listed in
  trait_conflicts.csv.
Across sources (D-027's same-page rule, extended; D-051)
  every row is kept (more toxic wins: the app takes the maximum severity), and an edible claim on a species that
  ANY source lists as toxic is shown as conditional. The cited row keeps the category its source states; the
  derived column category_effective holds what the app is given (bundle.trait_entry, warning_flags), and notes name
  the other source. Recomputed on every run, so it never ratchets a curator's row (older tables wrote the change
  into category; _undo_cross_source restores those). Every disagreement with NC State is written to
  results/tables/trait_conflicts.csv.
New columns (D-051 trait spec, defaults reproduce the old rows): scope ('' or humans_or_livestock), level ('',
cultivar or infraspecific), cultivar, propagate (True); and category_effective (derived, above).
Guards (D-051 (d), review): the build stops when raw/usda_plants/usda_toxicity.csv is missing while the previous
table has USDA PLANTS rows, and when any source's toxic rows fall (fewer rows, or a species losing every toxic row
of a source), unless --allow-drop is given.

Writes data/traits/species_traits.csv, results/tables/trait_coverage.csv and results/tables/trait_conflicts.csv,
and prints coverage by phylum / priority set / test-image share. Does not touch species_flags (D-051: re-running it
would change the training caps)."""
from __future__ import annotations

import re

import pandas as pd

from ..utils.config import REPO, RESULTS, data_root, load

SRC_NCSU = "NC State Extension Gardener Plant Toolbox"
CURATOR_NCSU = "auto:traits_ncsu"
SRC_CLEMSON = "Clemson Cooperative Extension Home & Garden Information Center (HGIC)"
CLEMSON_CSV = "data/traits/clemson_curated.csv"
COLS = ["scientific_name", "gbif_taxon_key", "common_name", "part", "category", "contact_toxic",
        "ingestion_toxic", "ingestion_severity", "conditions", "source_name", "source_url", "accessed",
        "curator", "notes", "scope", "level", "cultivar", "propagate", "category_effective"]
DEFAULTS = {"scope": "", "level": "", "cultivar": "", "propagate": True}       # D-051: old rows unchanged
# category_effective (derived by cross_source on every build) defaults to category: readers fall back to category
# when the column is absent or empty (warning_flags.norm_trait, bundle.trait_entry)
XSRC = "another cited source ({src}) lists this plant as toxic, so the edible claim is conditional"
SEV_RANK = {"low": 1, "moderate": 2, "high": 3}

PART = {"Leaves": "leaf", "Fruits": "fruit", "Roots": "root", "Flowers": "flower", "Stems": "stem",
        "Bark": "bark", "Seeds": "seed", "Sap/Juice": "sap", "Bulbs": "root", "Nectar": "flower",
        "Pollen": "flower", "Shoots": "shoot", "Tubers": "root", "Rhizomes": "root", "Nuts": "seed"}
EDIBLE_TAG = {"edible fruits": "fruit", "edible fruit": "fruit", "edible flowers": "flower",
              "edible flower": "flower", "edible leaves": "leaf", "edible leaf": "leaf", "edible nuts": "seed",
              "edible nut": "seed", "edible seeds": "seed", "edible seed": "seed", "edible roots": "root",
              "edible root": "root", "edible stems": "stem", "edible shoots": "shoot", "edible tubers": "root",
              "edible bark": "bark", "edible sap": "sap"}
EDIBLE_GENERIC = {"edible", "native edible", "edible weed", "easy edibles"}   # no part named
SEVERITY = {"Low": "low", "Medium": "moderate", "High": "high"}

# ---- the edible part named by the page's Edibility text (audit 2026-11-24: errors_found "Trait rows are matched
# through synonyms and lose their part information", edible_targeting_app-03). The page tags are often not the part
# the text is about: elderberry's "Cooked berries are edible" sat under part=flower, sycamore's and red maple's
# sap under seed, sassafras' roots, bark and leaves under fruit. The text names a part when a clause pairs a part
# word with an edible use; parts the text only names in a warning ("Avoid the seeds", "The pits, foliage, and
# stems are not", "CAUTION: The roots, seeds, and leaves are poisonous") are not edible claims. Anything this
# cannot read falls back to the page tags, as before. Missing a part only means "no listing"; naming a wrong one
# would put an edible claim on the wrong part, so every pattern below errs toward naming nothing.
TEXT_PART = [                                        # compound phrases first; each match is consumed
    (r"seed\s*pods?", "fruit"), (r"flower(?:ing)?\s+stalks?", "stem"),
    (r"flower(?:ing)?\s+(?:heads?|clusters?|buds?)", "flower"),
    (r"tuberous\s+roots?|tap\s*roots?|root\s*(?:stocks?|stalks?)|roots?|tubers?|bulbs?|bulblets?|rhizomes?|corms?",
     "root"),
    (r"fruits?|berry|berries|hips|plums?|maypops?|acorns?|pods?|legumes?", "fruit"),
    (r"seeds?|nuts?|nutmeats?|hazelnuts?|cobnuts?|peanuts?|pits", "seed"),
    (r"flowers?|petals?|blossoms?|nectar|pollen", "flower"),     # nectar, pollen -> flower as in PART above
    (r"leaf|leaves|foliage|folliage|greens|fronds?", "leaf"),
    (r"shoots?|spears?|fiddleheads?", "shoot"),
    (r"stems?|stalks?|pads", "stem"),
    (r"bark", "bark"), (r"sap", "sap"),
]
TEXT_PART = [(re.compile(rf"\b(?:{p})\b", re.I), part) for p, part in TEXT_PART]
# a clause counts only when it also says the part is used as food ...
EDIBLE_USE = re.compile(
    r"\b(?:edib\w*|eat|eats|eaten|eating|consum\w*|cook\w*|raw|boil\w*|roast\w*|fry|fried|bak\w*|steam\w*|"
    r"stews?|soups?|salads?|teas?|drinks?|beverages?|wines?|winemaking|jell(?:y|ies)|jams?|preserves|pies?|"
    r"syrups?|sugar|sweet\w*|flavou?r\w*|tast\w*|spic\w*|season\w*|garnish\w*|food|foods|vegetables?|cuisine|"
    r"dish|dishes|ingredient|flour|powder|coffee|substitute|snack|pickl\w*|sandwich\w*|desserts?|cand(?:y|ies)|"
    r"marmalade|thicken\w*|delicacy|palatable|nutritious|vitamins?|sour|tart|bitter|bland|juicy|peppery|"
    r"tangy|lemony|cider|sauces?|asparagus|spinach|store|stored|storage)\b", re.I)
# ... and says nothing against it (a warning names parts that are NOT the edible claim)
WARNING = re.compile(r"\b(?:not|never|no|avoid\w*|inedible|discard\w*|except\w*|poison\w*|toxi\w*|caution)\b|n't\b",
                     re.I)
STRONG_WARNING = re.compile(r"\b(?:never|avoid\w*|inedible|discard\w*|except\w*|poison\w*|toxi\w*)\b", re.I)
# not food for people: "Bees produce ... honey from the nectar", "Tea made from the roots ... to treat diarrhea"
NOT_FOOD = re.compile(r"\b(?:bees?|honey|fed to|treat|remed(?:y|ies)|medicin\w*|ailments?)\b", re.I)
# a bare list of parts ("Seeds", "Leaves, flowers, and bulbs.", "Young spears") is the source's list of edible parts
BARE_WORD = re.compile(r"^(?:and|or|young|tender|ripe|mature|fresh|dried|immature|unfolding|inner|the|its)$", re.I)
# words that are about something else: when the plant flowers, recipes that use other fruit
NOISE = re.compile(r"\b(?:before|after|until|when|while)\s+(?:the\s+)?(?:plants?\s+)?(?:flowers?|blooms?)"
                   r"(?:\s+(?:appear|are\s+in\s+bloom|open))?\b|\bfruit\s+(?:salads?|drinks?|juices?|dishes)\b|"
                   r"\bother\s+fruits?\b|\b\w+-like\b|\(.*?\)", re.I)          # "a nut-like flavor"
# NC State's forage template: "EDIBLE PARTS: ... HARVEST TIME: ... SAFE HANDLING PROCEDURES: ... CAUTION: ..."
HEADING = re.compile(r"\b(edible parts|harvest time|safe handling procedures?|caution|source)\s*:", re.I)


def _named(clause: str) -> list[str]:
    found = []
    for pat, part in TEXT_PART:
        if pat.search(clause):
            found.append(part)
            clause = pat.sub(" ", clause)
    return found


def text_parts(text) -> list[str]:
    """Parts the Edibility text names as eaten, in the PART vocabulary ([] when it names none)."""
    if not isinstance(text, str) or not text.strip():
        return []
    text = NOISE.sub(" ", text)
    chunks = HEADING.split(text)              # [before, heading, body, heading, body, ...]
    segments = [("", chunks[0])] + [(chunks[i].lower(), chunks[i + 1]) for i in range(1, len(chunks) - 1, 2)]
    parts: list[str] = []
    for heading, body in segments:
        if heading not in ("", "edible parts"):
            continue                          # harvest time / safe handling / source: procedure, not a claim;
                                              # caution: a warning
        # clauses: sentences (also "edible.Contains", no space), ";", " -- ", and "but/though/however" turns
        for clause in re.split(r"[.!?;]\s+|[.!?;]$|\.(?=[A-Z])|\s+--\s+|,?\s+\b(?:but|though|although|however)\b,?\s*",
                               body):
            words = re.findall(r"[A-Za-z']+", clause)
            named = _named(clause)
            if not named or NOT_FOOD.search(clause):
                continue
            bare = all(BARE_WORD.match(w) or _named(w) for w in words)
            # under an EDIBLE PARTS heading the use is given; only a strong warning cancels it
            # (Oxalis: "... eaten raw are not dangerous")
            if heading == "edible parts":
                ok = not STRONG_WARNING.search(clause)
            else:
                ok = (bare or EDIBLE_USE.search(clause)) and not WARNING.search(clause)
            if ok:
                parts += named
    return sorted(set(parts))


def _clip(s: str, n: int = 300) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def ncsu_rows(f: pd.DataFrame, common: dict[int, str]) -> list[dict]:
    rows = []
    for r in f.itertuples():
        cn = common.get(int(r.gbif_taxon_key)) or (r.common_names[0] if len(r.common_names) else "")
        base = {"scientific_name": r.scientific_name, "gbif_taxon_key": int(r.gbif_taxon_key),
                "common_name": cn, "source_name": SRC_NCSU,
                "source_url": r.url, "accessed": r.accessed, "curator": CURATOR_NCSU, **DEFAULTS}
        genus = getattr(r, "level", "species") == "genus"
        syn = (f"genus-level page ({r.page_name}), species not individually assessed; " if genus else
               f"page filed under synonym {r.page_name}; " if r.page_name != r.scientific_name else "")
        toxic = bool(r.has_poison_section)
        contact = int(r.contact_dermatitis == "Yes")
        if toxic:
            sev = SEVERITY.get(r.poison_severity, "")
            parts = sorted({PART.get(p, p.lower()) for p in r.poison_parts}) or ["whole"]
            unknown = [p for p in r.poison_parts if p not in PART]
            note = (f"{syn}severity {r.poison_severity or 'not given'}; toxic principle: {_clip(r.poison_principle, 120)}; "
                    f"symptoms: {_clip(r.poison_symptoms)}" + (f"; unmapped parts {unknown}" if unknown else ""))
            for p in parts:
                rows.append({**base, "part": p, "category": "toxic", "contact_toxic": contact, "ingestion_toxic": 1,
                             "ingestion_severity": sev, "conditions": "", "notes": note})
        tag_parts = sorted({EDIBLE_TAG[t.lower()] for t in r.tags if t.lower() in EDIBLE_TAG})
        generic = any(t.lower() in EDIBLE_GENERIC for t in r.tags)
        # the part comes from the Edibility text when it names one; the tags only when it names none
        edible_parts = text_parts(r.edibility) or tag_parts
        if "Edible" in list(r.plant_type) or tag_parts or generic:
            cat = "conditional" if toxic or genus else "edible"
            note = syn + ("source also lists this plant as poisonous to humans; edible use only as the source "
                          "describes" if toxic else "edible claim made for the genus" if genus else "")
            for p in edible_parts or ["unspecified"]:
                rows.append({**base, "part": p, "category": cat, "contact_toxic": contact if toxic else 0,
                             "ingestion_toxic": 0, "ingestion_severity": "", "conditions": _clip(r.edibility, 400),
                             "notes": note.strip("; ")})
    return rows


def clemson_rows(common: dict[int, str], sp: pd.DataFrame, path=None) -> list[dict]:
    """data/traits/clemson_curated.csv -> species_traits rows (curator hand:clemson-hgic-<date>)."""
    p = path or (REPO / CLEMSON_CSV)
    if not p.exists():
        return []
    c = pd.read_csv(p, keep_default_na=False)
    c = c[c.get("status", pd.Series("use", index=c.index)) == "use"]       # 'held: <reason>' rows are listed, not used
    key = dict(zip(sp.scientific_name, sp.gbif_taxon_key.astype(int)))
    rows = []
    for r in c.itertuples():
        assert r.scientific_name in key, f"{CLEMSON_CSV}: {r.scientific_name} is not a label species"
        assert r.category in ("toxic", "edible", "conditional"), r.category
        assert r.ingestion_severity in ("", "low", "moderate", "high"), r.ingestion_severity
        k = key[r.scientific_name]
        rows.append({"scientific_name": r.scientific_name, "gbif_taxon_key": k, "common_name": common.get(k, ""),
                     "part": r.part, "category": r.category, "contact_toxic": int(r.contact_toxic),
                     "ingestion_toxic": int(r.ingestion_toxic), "ingestion_severity": r.ingestion_severity,
                     "conditions": r.fact if r.category != "toxic" else "", "source_name": SRC_CLEMSON,
                     "source_url": r.source_url, "accessed": r.accessed, "curator": r.curator,
                     "notes": ("Clemson HGIC: " + r.fact if r.category == "toxic" else "") +
                              ("; severity not stated by the source" if r.category == "toxic" and not r.ingestion_severity else ""),
                     **DEFAULTS})
    return rows


XSRC_RE = r";?\s*another cited source \([^)]*\) lists this plant as toxic, so the edible claim is conditional"


def _undo_cross_source(keep: pd.DataFrame) -> pd.DataFrame:
    """Kept (hand) rows: drop the cross-source note before the rule runs again, and restore the curator's edible
    claim where an older table wrote the change into category (before category_effective existed)."""
    keep = keep.copy()
    notes = keep.notes.fillna("").astype(str)
    marked = notes.str.contains("another cited source (", regex=False)
    keep.loc[marked & (keep.category == "conditional"), "category"] = "edible"
    keep.loc[marked, "notes"] = notes[marked].str.replace(XSRC_RE, "", regex=True).str.strip("; ")
    if "category_effective" in keep.columns:
        keep["category_effective"] = keep.category
    return keep


def cross_source(traits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """D-027's same-page rule across sources: an edible claim on a species that any source lists as toxic is shown
    as conditional (more toxic wins). The cited category stays; category_effective gets 'conditional' and notes
    name the other source. Returns the table and the changed rows."""
    tox = traits[traits.category == "toxic"].groupby("scientific_name").source_name.apply(lambda x: sorted(set(x))).to_dict()
    m = (traits.category == "edible") & traits.scientific_name.isin(tox)
    t = traits.copy()
    t["category_effective"] = t.category
    srcs = t.loc[m, "scientific_name"].map(lambda n: " and ".join(tox[n]))
    t.loc[m, "category_effective"] = "conditional"
    note = srcs.map(lambda x: XSRC.format(src=x))
    t.loc[m, "notes"] = (t.loc[m, "notes"].fillna("").astype(str) + "; " + note).str.strip("; ")
    return t, t[m]


def effective(traits: pd.DataFrame) -> pd.Series:
    """The category the app is given: category_effective where the table has it, else category (older tables)."""
    if "category_effective" not in traits.columns:
        return traits.category
    e = traits.category_effective
    return e.where(e.notna() & (e.astype(str) != ""), traits.category)


def source_drops(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """Per source, toxic rows that a rebuild would lose: fewer toxic rows, or a species losing every toxic row of
    that source. Automatic toxic rows are never replaced by curation, so a drop means a lost or changed input."""
    out = []
    ot, nt = old[old.category == "toxic"], new[new.category == "toxic"]
    for src, g in ot.groupby("source_name"):
        ng = nt[nt.source_name == src]
        lost = sorted(set(g.scientific_name) - set(ng.scientific_name))
        if len(ng) < len(g) or lost:
            out.append(f"{src}: toxic rows {len(g)} -> {len(ng)}; species losing every toxic row of this source: "
                       f"{len(lost)}{' e.g. ' + ', '.join(lost[:8]) if lost else ''}")
    return out


def _max_sev(d: pd.DataFrame) -> str:
    """Highest severity of toxic rows ('' when any row leaves it unstated, as the app ranks it)."""
    v = [x if isinstance(x, str) else "" for x in d.ingestion_severity]
    if not v or any(x not in SEV_RANK for x in v):
        return ""
    return max(v, key=SEV_RANK.get)


def conflicts(traits: pd.DataFrame, usda: pd.DataFrame | None, changed: pd.DataFrame,
              infra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every disagreement between NC State and the second sources, one row per species and kind. infra is
    traits_usda's raw/usda_plants/infraspecific.csv: var./ssp. ratings not applied to the label species are listed
    (kind usda_subtaxon_not_used) so the decision is visible here, not only in the data folder."""
    from .traits_usda import USDA_SEV, SRC_USDA
    out = []
    nc = traits[traits.source_name == SRC_NCSU]
    nct = nc[nc.category == "toxic"]
    nc_sev = {n: _max_sev(g) for n, g in nct.groupby("scientific_name")}
    nc_edible = set(nc[nc.category.isin(["edible", "conditional"])].scientific_name)
    nc_any = set(nc.scientific_name)
    us = traits[(traits.source_name == SRC_USDA) & (traits.category == "toxic")]
    for n, g in us.groupby("scientific_name"):
        sp_level = g[g.level == ""]
        u = _max_sev(g)
        what = "; ".join(f"{c}" for c in g.conditions)
        if n in nc_sev:
            ns = nc_sev[n] or "unstated"
            if ns != "unstated" and SEV_RANK[u] > SEV_RANK[ns]:
                out.append({"scientific_name": n, "kind": "usda_higher", "nc_state": ns, "other": u, "detail": what,
                            "effect": "species severity raised to the USDA rating (D-051 user decision 1)"})
            elif ns == "unstated" or SEV_RANK[u] < SEV_RANK[ns]:
                out.append({"scientific_name": n, "kind": "usda_lower" if ns != "unstated" else "usda_vs_unstated",
                            "nc_state": ns, "other": u, "detail": what, "effect": "NC State's row stands (more toxic wins)"})
        elif n in nc_edible:
            out.append({"scientific_name": n, "kind": "edible_vs_toxic", "nc_state": "edible, no poison section", "other": u,
                        "detail": what, "effect": "NC State edible claim becomes conditional"})
        elif n in nc_any:
            out.append({"scientific_name": n, "kind": "usda_toxic_nc_not", "nc_state": "page, no poison section", "other": u,
                        "detail": what, "effect": "USDA row flags the species"})
        if len(sp_level) == 0 and (g.level == "cultivar").any():
            out.append({"scientific_name": n, "kind": "cultivar_only", "nc_state": nc_sev.get(n, "no toxic row") or "unstated",
                        "other": u, "detail": what, "effect": "flags its own species only (propagate False)"})
    if usda is not None and len(usda):
        none = usda[(usda.value == "None") & (usda.level == "")]
        rated = set(usda[usda.value.isin(USDA_SEV)].scientific_name)
        for n in sorted(set(none.scientific_name) - rated):
            if n in nc_sev:
                out.append({"scientific_name": n, "kind": "usda_none_vs_toxic", "nc_state": nc_sev[n] or "unstated",
                            "other": "None", "detail": "USDA PLANTS Toxicity: None", "effect": "no row; None never lowers NC State"})
    if infra is not None and len(infra):
        for r in infra.itertuples():
            vals = [v for v in str(r.values).split(";") if v in USDA_SEV]
            if str(r.used).lower() == "true" or not vals:
                continue
            sp_rated = str(r.species_level_rated).lower() == "true"
            why = ("the species has its own species-level USDA rating" if sp_rated else
                   "a different subtaxon from the label species (not the autonym)")
            out.append({"scientific_name": r.scientific_name, "kind": "usda_subtaxon_not_used",
                        "nc_state": nc_sev.get(r.scientific_name, "no toxic row") or "unstated",
                        "other": ";".join(USDA_SEV[v] for v in vals),
                        "detail": f"USDA PLANTS Toxicity: {';'.join(vals)} for {r.subtaxon} ({r.symbol})",
                        "effect": f"not applied: {why}"})
    cl = traits[traits.source_name == SRC_CLEMSON]
    for r in cl.itertuples():
        ns = nc_sev.get(r.scientific_name)
        if r.category == "toxic":
            kind = "clemson_new_toxic" if ns is None else "clemson_adds_part_or_route"
            eff = ("adds " + ("contact " if r.contact_toxic else "") + ("ingestion " if r.ingestion_toxic else "") + f"for {r.part}")
            if ns and not (r.ingestion_severity if isinstance(r.ingestion_severity, str) else ""):
                eff += f"; the species' severity now reads 'not stated' (NC State {ns}; still serious)"
            out.append({"scientific_name": r.scientific_name, "kind": kind, "nc_state": ns or "no toxic row",
                        "other": r.ingestion_severity if isinstance(r.ingestion_severity, str) and r.ingestion_severity else "unstated",
                        "detail": r.notes, "effect": eff})
    cp = REPO / CLEMSON_CSV
    if cp.exists():
        cc = pd.read_csv(cp, keep_default_na=False)
        for r in cc[cc.get("status", pd.Series("use", index=cc.index)) != "use"].itertuples():
            out.append({"scientific_name": r.scientific_name, "kind": "clemson_held", "nc_state": nc_sev.get(r.scientific_name, ""),
                        "other": r.ingestion_severity or "unstated", "detail": f"Clemson HGIC: {r.fact} ({r.part})",
                        "effect": r.status})
    for r in changed.itertuples():
        out.append({"scientific_name": r.scientific_name, "kind": "edible_made_conditional", "nc_state": "", "other": "",
                    "detail": f"{r.source_name}: {r.part}", "effect": r.notes.split("; ")[-1]})
    cols = ["scientific_name", "kind", "nc_state", "other", "detail", "effect"]
    return pd.DataFrame(out, columns=cols).sort_values(["kind", "scientific_name"]).reset_index(drop=True)


def coverage(traits: pd.DataFrame, sp: pd.DataFrame, pages: pd.DataFrame) -> pd.DataFrame:
    from .traits_usda import SRC_USDA
    traits = traits.assign(category=effective(traits))     # what the app is given (cross-source conditional)
    g = traits.groupby("gbif_taxon_key")
    flags = pd.DataFrame({
        "any_row": g.size() > 0,
        "toxic": g.apply(lambda d: (d.category == "toxic").any()),
        "contact_toxic": g.contact_toxic.max() == 1,
        "ingestion_toxic": g.ingestion_toxic.max() == 1,
        "edible": g.apply(lambda d: (d.category == "edible").any()),
        "conditional": g.apply(lambda d: (d.category == "conditional").any()),
        "usda_row": g.apply(lambda d: (d.source_name == SRC_USDA).any()),
        "clemson_row": g.apply(lambda d: (d.source_name == SRC_CLEMSON).any()),
    })
    df = sp.set_index("gbif_taxon_key")[["scientific_name", "phylum", "n_regional", "n_test", "must_include",
                                          "is_lookalike"]].join(flags)
    df["has_source_page"] = df.index.isin(pages.gbif_taxon_key)
    df["has_species_page"] = df.index.isin(pages.loc[pages.get("level", "species") == "species", "gbif_taxon_key"])
    df[flags.columns] = df[flags.columns].fillna(False).astype(bool)
    sets = {"all": df.index == df.index, "must_include": df.must_include, "lookalike": df.is_lookalike,
            "top500_regional": df.n_regional.rank(ascending=False, method="first") <= 500}
    for ph in df.phylum.dropna().unique():
        sets[ph] = df.phylum == ph
    out = []
    for name, m in sets.items():
        d = df[m]
        nt = max(d.n_test.sum(), 1)
        out.append({"set": name, "species": len(d), "with_species_page": int(d.has_species_page.sum()),
                    "with_page": int(d.has_source_page.sum()),
                    "with_rows": int(d.any_row.sum()), "toxic": int(d.toxic.sum()),
                    "contact_toxic": int(d.contact_toxic.sum()), "ingestion_toxic": int(d.ingestion_toxic.sum()),
                    "edible": int(d.edible.sum()), "conditional": int(d.conditional.sum()),
                    "with_usda_row": int(d.usda_row.sum()), "with_clemson_row": int(d.clemson_row.sum()),
                    "test_images": int(d.n_test.sum()),
                    "test_image_share_with_page": round(d.loc[d.has_source_page, "n_test"].sum() / nt, 4),
                    "test_image_share_with_rows": round(d.loc[d.any_row, "n_test"].sum() / nt, 4),
                    "test_image_share_toxic": round(d.loc[d.toxic, "n_test"].sum() / nt, 4)})
    return pd.DataFrame(out)


def build(root=None, write: bool = True, allow_drop: bool = False) -> pd.DataFrame:
    """Regenerate species_traits.csv from NC State, USDA PLANTS and the Clemson layer, keeping hand rows. Stops
    (SystemExit) before writing when a source's toxic rows would fall, unless allow_drop."""
    from .traits_usda import usda_rows
    root = root or data_root()
    path = REPO / load("species")["traits"]
    old = pd.read_csv(path)
    for c, v in DEFAULTS.items():
        if c not in old.columns:
            old[c] = v
    old[["scope", "level", "cultivar"]] = old[["scope", "level", "cultivar"]].fillna("")
    keep = old[~old.curator.fillna("").str.startswith("auto:") & (old.source_name != SRC_CLEMSON)]
    keep = _undo_cross_source(keep)
    pages = pd.read_parquet(root / "raw/ncsu/ncsu_fields.parquet")
    sp = pd.read_parquet(root / "manifests/species.parquet")
    common = dict(zip(sp.gbif_taxon_key.astype(int), sp.common_name.fillna("")))
    from .traits_usda import SRC_USDA
    ucsv = root / "raw/usda_plants/usda_toxicity.csv"
    usda = pd.read_csv(ucsv, keep_default_na=False) if ucsv.exists() else None
    u_rows = usda_rows(usda, common) if usda is not None else []
    if usda is None:
        n_old = int((old.source_name == SRC_USDA).sum())
        if n_old and not allow_drop:
            raise SystemExit(f"{ucsv} is missing but {path.name} has {n_old} USDA PLANTS rows: run traits_usda fetch "
                             f"and parse first (or pass --allow-drop to remove them on purpose)")
        print(f"warning: {ucsv} missing (run traits_usda fetch/parse): no USDA rows", flush=True)
    icsv = root / "raw/usda_plants/infraspecific.csv"
    infra = pd.read_csv(icsv, keep_default_na=False) if icsv.exists() else None
    c_rows = clemson_rows(common, sp)
    new = pd.DataFrame(ncsu_rows(pages, common) + u_rows + c_rows, columns=COLS)
    # A hand-curated row replaces the automatic edible/conditional rows of its species and page (the curator
    # has read that page's text: audit 2026-11-24, the conditional rows whose text is a warning). Automatic
    # toxic rows always stay, so a curation can add caution but never silently remove a cited toxic row.
    curated = set(zip(keep.scientific_name, keep.source_url))
    replaced = new.category.isin(["edible", "conditional"]) & pd.Series(
        [k in curated for k in zip(new.scientific_name, new.source_url)], index=new.index)
    new = new[~replaced]
    traits = pd.concat([keep, new], ignore_index=True)[COLS]
    traits, changed = cross_source(traits)
    traits["propagate"] = traits.propagate.map(lambda v: str(v).strip().lower() not in ("false", "0", ""))
    traits = traits.sort_values(["scientific_name", "category", "part", "source_name", "level", "cultivar"]).reset_index(drop=True)
    drops = source_drops(old, traits)
    if drops and write:
        msg = "toxic rows would fall: " + " | ".join(drops)
        if not allow_drop:
            raise SystemExit(f"{msg}; nothing written (pass --allow-drop if this is intended)")
        print(f"warning (--allow-drop): {msg}", flush=True)
    if write:
        traits.to_csv(path, index=False)
        cov = coverage(traits, sp, pages)
        cov.to_csv(RESULTS / "tables" / "trait_coverage.csv", index=False)
        conf = conflicts(traits, usda, changed, infra)
        conf.to_csv(RESULTS / "tables" / "trait_conflicts.csv", index=False)
        print(f"wrote {len(traits)} rows ({len(new) - len(u_rows) - len(c_rows)} from {SRC_NCSU}, {len(u_rows)} USDA PLANTS, "
              f"{len(c_rows)} Clemson HGIC, {len(keep)} hand-curated kept, {int(replaced.sum())} automatic edible/conditional "
              f"rows replaced by them, {len(changed)} edible rows shown as conditional across sources in category_effective) -> {path}")
        print(f"conflicts: {conf.kind.value_counts().to_dict()} -> results/tables/trait_conflicts.csv")
        print(cov.to_string(index=False))
    return traits


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-drop", action="store_true",
                    help="write the table even when a source's toxic rows fall (a lost input is otherwise an error)")
    build(allow_drop=ap.parse_args().allow_drop)


if __name__ == "__main__":
    main()
