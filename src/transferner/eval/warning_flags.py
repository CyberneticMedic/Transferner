"""Warning-flag rules, false positives preferred over false negatives (user, 2026-11-24; D-038).

Ground truth: a photo is "toxic" when its true species has a cited toxic row (data/traits/species_traits.csv);
"serious" when one of those rows has moderate/high severity or is contact-toxic. A rule MISSES a toxic photo
when it raises no flag, and FALSE-ALARMS on a non-toxic photo when it raises one. Regional photos only (val
selects, test reports). A miss rate here is never a safety claim: absence of a cited toxic row is not "safe".

Capture (BioCLIP probe, cached embeddings) - a flag is a caution banner:
  top5          a cited toxic species in the top 5 (app 0.4)
  top5+rel      ... or a candidate without trait rows whose genus has a cited toxic species ("relative")
  p>=t (+rel)   any cited toxic (or relative) species with probability >= t anywhere in the 4,411
  app0.5 ...    D-038 as shipped in 0.4.1-0.5: any toxic, conditional or relative species in the top 5 at any
                probability, or a toxic or relative species at p >= 0.005 anywhere
  app0.6 ...    D-044 as shipped (core/Capture.kt CaptureRules.caution, bundle tuning.json), on probabilities
                merged over the 28 name twins as the app does: toxic + relative probability summed over all
                4,411 >= banner_sum, or a conditional-only species in the top 5 at >= conditional_min;
                "strong" = the sum >= banner_strong
  app <rules> banner   (D-051) the same banner computed from TraitRules, the exact Python mirror of core/Traits.kt
                (TraitSummary.of, WarningIndex, CaptureRules.caution, cautionHeadline) under --rules: app072 (app
                0.7.2 as shipped) or d051 (the D-051 trait spec). Its severity-aware miss counts a serious-truth
                photo as missed when the banner is absent OR its headline is not serious ("a poisonous candidate"
                or "relative of a poisonous species"; the headline ranks the shown candidates and the "also
                possible" ones as ResultScreen does).
Live (detector whole-frame genus, cached float logits) - a flag is the live warning row:
  any toxic / serious genus p>=t   a genus with probability >= t holding a cited toxic (serious) species
  app0.6 live ...  ml/Models.kt LiveDetector.run: a toxic genus among the top 8 at p >= 0.02 (LIVE_MIN_P); on a
                   single photo the warning EMA equals the frame. "+presence" also applies the plant-presence
                   gate (top-5 mass of the frame >= presence_warn), which hides the row on frames that look like
                   no known plant. "walk haptic": the walk-mode long buzz (AppViewModel), mass of the genera the
                   app counts as serious >= toxic_haptic on a frame that passes the gate.
  app <rules> live ...  the same with WarningIndex.warnLevel from TraitRules; severity-aware: the row must read
                   "Possibly poisonous" (a flagged genus at level 2).
  app <rules> walk haptic  the walk-mode buzz: mass of the genera at BUZZ level 2 (WarningIndex.buzzLevel). Under
                   app072 that is the live level; under d051 (user decision 4, 2026-11-30) it is the live level
                   computed from the human-scoped rows only (scope ''), so a USDA rating raises the on-screen row but
                   never buzzes. "variant: every live-level-2 genus" is the rejected alternative (USDA rows buzz too).
The audit (errors_found "Warning evaluation does not measure the app's rules..."; capture_lookalike_resolution-4,
live_int8_precision-warnings-objectness) found the old rows differ from the app on both paths; the app rows
are the ones to quote.

Trait tables (D-051): --traits is the table the app's flags are built from (CSV like species_traits.csv, or a
bundle catalog.json); --truth is the ground-truth table, filtered by --truth-scope: "human" keeps rows whose scope
is '' (NC State, Clemson HGIC and hand rows: sources that speak about people; the primary truth), "all" keeps every
row (USDA PLANTS included, labelled "people or livestock"). Several scopes may be given; the default is human,all,
reported in that order, and a scope whose truth is identical to an earlier one (a table without USDA rows) is
reported once. Read "all" with care: when --traits holds the USDA rows too, they are both truth and flags.

Every rule is reported per photo (weighting "photo", the old rows unchanged) and encounter-weighted
(eval/encounter.py: each species, or with --weighting genus each genus, carries its share of regional GBIF
sightings; audit evaluation-power-and-weighting). The live val slice is 1,304 photos (about 235 toxic), so its
rates are +-3 pt; read test.
  python -m transferner.eval.warning_flags [--live mnv4_shared] [--logits image_logits.npz] [--weighting species]
      [--traits T.csv] [--rules d051] [--truth data/traits/species_traits.csv --truth-scope human,all] [--rows app]
  python -m transferner.eval.warning_flags --write-parity tests/fixtures/warning_parity.json   (no data needed)"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LIVE_MIN_P = 0.02            # Traits.kt WarningIndex.LIVE_MIN_P: not in tuning.json
CAPTURE_MIN_P_05 = 0.005     # Traits.kt WarningIndex.CAPTURE_MIN_P: the 0.4.1-0.5 banner (D-038)
ALSO_MIN_P = 0.0005          # Capture.kt CaptureRules.caution: "also possible" candidates outside the top 5


def topk_idx(p: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest entries per row, unordered (the rules only ask "is it among the top k")."""
    return np.argpartition(-p, k, axis=1)[:, :k]


def name_twins(sp: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Capture.kt NameAliases (audit capture_model-1): per class index, the first index of its scientific name,
    and the twin indices whose probability the app folds onto it. sp is species.parquet sorted by class_idx."""
    canon = sp.groupby("scientific_name").class_idx.transform("min").to_numpy()
    twin = np.where(canon != np.arange(len(sp)))[0]
    assert len(set(canon[twin])) == len(twin), "a name with more than two classes"
    return canon, twin


def merge_twins(p: np.ndarray, canon: np.ndarray, twin: np.ndarray) -> np.ndarray:
    """Species probabilities as the app 0.6 sees them: each twin's mass summed onto its first index."""
    pm = p.copy()
    pm[:, canon[twin]] += p[:, twin]
    pm[:, twin] = 0
    return pm


# ===================================================================== the app's trait rules (core/Traits.kt)
# A line-by-line mirror of app 0.7.2's TraitSummary / WarningIndex / cautionHeadline ("app072"), and of the D-051
# trait spec ("d051"), which the app's next version implements in Kotlin and tests against the same fixture
# (tests/fixtures/warning_parity.json, written by parity_fixture()). Changes in d051:
#   (a) severity = the maximum over ALL toxic rows (USDA PLANTS included); unstated ranks as serious (as before).
#   (b) relatives, the congener union and the live genus level use only rows with propagate == True; every toxic
#       row, propagating or not, flags its own species.
#   (c) carrot family (RISKY_FAMILIES): live level = max(genus level, family level); a carrot-family species WITH
#       rows also gets the congener union over the family's cited toxic species (propagating rows). Species
#       without rows keep the family relatives as before, and (user, 2026-11-30) also get the family's when their
#       genus relatives are all mild (Daucus pusillus names the hemlocks). In the carrot-family union an own "whole"
#       row covers only rows it is at least as severe as (lovage gets the hemlock line).
#   buzz (user decision 4): the walk-mode buzz level is the live level computed from scope '' rows only.

SEV_ORDER = ("low", "moderate", "high")
RISKY_FAMILIES = frozenset({"Apiaceae"})
RULES = ("app072", "d051")
SCOPE_LIVESTOCK = "humans_or_livestock"


def _s(v) -> str:
    return v if isinstance(v, str) else ""


def _b(v, default: bool = True) -> bool:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
        return default
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def norm_trait(t: dict) -> dict:
    """A catalog trait object or a species_traits.csv row, with the D-051 defaults (old rows: scope '', level '',
    cultivar '', propagate True). The category is the one the app is given: a CSV row's category_effective (the
    cross-source conditional, traits_build) when set, else its category; a catalog object already carries it."""
    return {"part": _s(t.get("part")), "category": _s(t.get("category_effective")) or _s(t.get("category")),
            "contact_toxic": int(t.get("contact_toxic") or 0), "ingestion_toxic": int(t.get("ingestion_toxic") or 0),
            "severity": _s(t.get("severity", t.get("ingestion_severity"))),
            "scope": _s(t.get("scope")), "level": _s(t.get("level")), "cultivar": _s(t.get("cultivar")),
            "propagate": _b(t.get("propagate"), True), "source": _s(t.get("source", t.get("source_name")))}


def species_from_table(tr: pd.DataFrame, sp: pd.DataFrame) -> list[dict]:
    """Catalog-like species dicts (i, name, common, genus, family, traits) from a trait table and species.parquet."""
    rows = {n: [norm_trait(r) for r in g.to_dict("records")] for n, g in tr.groupby("scientific_name")}
    sp = sp.sort_values("class_idx")
    return [{"i": int(r.class_idx), "name": r.scientific_name, "common": _s(r.common_name), "genus": r.genus,
             "family": r.family, "traits": rows.get(r.scientific_name, [])} for r in sp.itertuples()]


def species_from_catalog(cat: dict) -> list[dict]:
    return [{"i": int(e["i"]), "name": e["name"], "common": e.get("common", ""), "genus": e["genus"],
             "family": e["family"], "traits": [norm_trait(t) for t in e.get("traits", [])]} for e in cat["species"]]


def load_traits(path: Path, sp: pd.DataFrame | None = None) -> list[dict]:
    """--traits / --truth: a species_traits.csv-like CSV (needs species.parquet) or a bundle catalog.json."""
    path = Path(path)
    if path.suffix == ".json":
        return species_from_catalog(json.loads(path.read_text()))
    assert sp is not None, "a CSV trait table needs species.parquet"
    return species_from_table(pd.read_csv(path), sp)


@dataclass(frozen=True)
class Own:
    """TraitSummary.own: what a species' own rows say."""
    has_data: bool
    ingestion_toxic: bool
    contact_toxic: bool
    severity: str
    toxic_parts: tuple
    edible_parts: tuple
    conditional_parts: tuple
    livestock_only: bool = False          # every toxic row is humans_or_livestock (USDA): chip claims no route/part

    @property
    def toxic(self) -> bool:
        return self.ingestion_toxic or self.contact_toxic

    @property
    def serious(self) -> bool:
        return self.toxic and self.severity != "low"


def own(traits: list[dict]) -> Own:
    tox = [t for t in traits if t["category"] == "toxic"]
    sevs = [t["severity"].lower() for t in tox]
    sev = "" if not sevs or any(s not in SEV_ORDER for s in sevs) else max(sevs, key=SEV_ORDER.index)
    dist = lambda xs: tuple(dict.fromkeys(xs))
    return Own(has_data=len(traits) > 0, ingestion_toxic=any(t["ingestion_toxic"] == 1 for t in tox),
               contact_toxic=any(t["contact_toxic"] == 1 for t in tox), severity=sev,
               toxic_parts=dist(t["part"] for t in tox),
               edible_parts=dist(t["part"] for t in traits if t["category"] == "edible"),
               conditional_parts=dist(t["part"] for t in traits if t["category"] == "conditional"),
               livestock_only=bool(tox) and all(t["scope"] == SCOPE_LIVESTOCK for t in tox))


@dataclass
class Summary:
    """TraitSummary.of(species, index) plus the two ranks the monotone check compares."""
    own: Own
    relatives: list = field(default_factory=list)          # [(species dict, Own)]
    relative_level: str = "genus"
    congener: dict | None = None                            # {"genus", "parts", "severity", "serious", "species", "level"}

    toxic = property(lambda self: self.own.toxic)
    serious = property(lambda self: self.own.serious)
    severity = property(lambda self: self.own.severity)
    relative = property(lambda self: (not self.own.has_data) and len(self.relatives) > 0)
    relative_serious = property(lambda self: self.relative and any(o.serious for _, o in self.relatives))
    congener_serious = property(lambda self: self.congener is not None and self.congener["serious"])

    @property
    def needs_caution(self) -> bool:
        return self.toxic or len(self.own.conditional_parts) > 0 or self.relative or self.congener is not None

    @property
    def banner_rank(self) -> int:
        """cautionHeadline for this species alone: 5 a poisonous candidate, 4 relative of a poisonous species,
        3 some parts mildly toxic, 2 relative of a mildly toxic species, 1 edible only with conditions, 0 none."""
        if self.serious:
            return 5
        if self.relative_serious or self.congener_serious:
            return 4
        if self.toxic:
            return 3
        if self.relative or self.congener is not None:
            return 2
        return 1 if self.own.conditional_parts else 0

    @property
    def chip_rank(self) -> int:
        """TraitSummary.chip's branch, ranked: 5 poisonous/toxic (serious), 4 relative of a poisonous species,
        3 mildly toxic (own rows), 2 relative of a mildly toxic species or other <genus> species toxic,
        1 edible only with conditions, 0 no caution."""
        o = self.own
        if self.relative:
            return 4 if self.relative_serious else 2
        if not o.has_data:
            return 0
        if o.serious:
            return 5
        if o.toxic:
            return 3
        if self.congener is not None:
            return 2
        return 1 if o.conditional_parts else 0

    def fields(self) -> dict:
        """What the Kotlin parity test compares (congener_parts sorted alphabetically)."""
        c = self.congener
        return {"toxic": self.toxic, "serious": self.serious, "severity": self.severity, "relative": self.relative,
                "relative_serious": self.relative_serious, "relative_level": self.relative_level,
                "congener": c is not None, "congener_serious": self.congener_serious,
                "congener_severity": c["severity"] if c else "", "congener_parts": sorted(c["parts"]) if c else [],
                "needs_caution": self.needs_caution}


def _toxic_index(species: list[dict], keep) -> tuple[dict, dict]:
    """(by genus, by risky family) of the species that are toxic by the rows keep() passes, serious first, then by name."""
    tox = []
    for s in species:
        o = own([t for t in s["traits"] if keep(t)])
        if o.toxic:
            tox.append((s, o))
    tox.sort(key=lambda x: (not x[1].serious, x[0]["name"]))
    by_genus: dict[str, list] = {}
    by_family: dict[str, list] = {}
    for s, o in tox:
        by_genus.setdefault(s["genus"], []).append((s, o))
        if s["family"] in RISKY_FAMILIES:
            by_family.setdefault(s["family"], []).append((s, o))
    return by_genus, by_family


def _level(g: list, f: list) -> tuple[int, int]:
    return (2 if any(o.serious for _, o in g) else 1 if g else 0), (2 if any(o.serious for _, o in f) else 1 if f else 0)


class Index:
    """WarningIndex: cited toxic species per genus (and per risky family). Under d051 a species enters the index
    by its propagating rows only, and the walk-mode buzz reads a second index of the human-scoped rows (scope '')."""

    def __init__(self, species: list[dict], rules: str):
        assert rules in RULES, rules
        self.rules = rules
        self.by_genus, self.by_family = _toxic_index(species, (lambda t: True) if rules == "app072" else (lambda t: t["propagate"]))
        self.human_by_genus, self.human_by_family = ({}, {}) if rules == "app072" else \
            _toxic_index(species, lambda t: t["propagate"] and t["scope"] == "")

    def toxic_in(self, genus: str) -> list:
        return self.by_genus.get(genus, [])

    def relatives_of(self, s: dict) -> list:
        g = [x for x in self.toxic_in(s["genus"]) if x[0]["i"] != s["i"]]
        if s["family"] not in RISKY_FAMILIES:
            return g
        fam = [x for x in self.by_family.get(s["family"], []) if x[0]["i"] != s["i"]]
        if self.rules == "app072":
            return g or fam
        if any(o.serious for _, o in g):                # d051: a serious congener already names the danger
            return g
        seen = {x[0]["i"] for x in g}                   # all mild (or none): the family's too, serious first (stable)
        return sorted(g + [x for x in fam if x[0]["i"] not in seen], key=lambda x: not x[1].serious)

    def warn_level(self, genus: str, family: str) -> int:
        g = self.by_genus.get(genus, [])
        gl, fl = _level(g, self.by_family.get(family, []) if family in RISKY_FAMILIES else [])
        if self.rules == "app072":
            return gl if g else fl                     # a genus with its own cited species never takes the family's
        return max(gl, fl)                             # d051 (c)

    def buzz_level(self, genus: str, family: str) -> int:
        """WarningIndex.buzzLevel: the walk-mode buzz fires on level 2. app072 buzzes on the live level; d051 (user
        decision 4) on the live level computed from the human-scoped rows only, carrot-family rule included."""
        if self.rules == "app072":
            return self.warn_level(genus, family)
        gl, fl = _level(self.human_by_genus.get(genus, []),
                        self.human_by_family.get(family, []) if family in RISKY_FAMILIES else [])
        return max(gl, fl)


def _sev_rank(v: str) -> int:
    """low 0, moderate 1, high 2; unstated (or unknown) 3, as it is treated as serious (TraitSummary.sevRank)."""
    v = v.lower()
    return SEV_ORDER.index(v) if v in SEV_ORDER else len(SEV_ORDER)


def _covers(s: dict, o: Own, t: dict) -> bool:
    """d051 (TraitSummary.covers): a part the species' own rows list covers that part, and 'whole' covers every part
    (as app 0.7.2). USDA's 'unspecified' names no part, so it is covered only by an own species-level row with no part
    stated, or an own 'whole' row, at least as severe: an own USDA Slight row must not hide a congener's Moderate.
    Carrot family (user, 2026-11-30): an own 'whole' row covers only rows it is at least as severe as (lovage's mild
    'whole' no longer hides the hemlocks); a named part it lists still covers that part."""
    def own_at_least(parts) -> bool:
        return any(r["category"] == "toxic" and r["part"] in parts and r["level"] in ("", "species")
                   and _sev_rank(r["severity"]) >= _sev_rank(t["severity"]) for r in s["traits"])
    if t["part"] == "unspecified":
        return own_at_least(("unspecified", "whole"))
    if s["family"] in RISKY_FAMILIES:
        return (t["part"] != "whole" and t["part"] in o.toxic_parts) or own_at_least(("whole",))
    return "whole" in o.toxic_parts or t["part"] in o.toxic_parts


def _congener(s: dict, o: Own, index: Index) -> dict | None:
    if index.rules == "app072" and "whole" in o.toxic_parts:   # its own rows already list every part
        return None
    others, seen = [], set()
    pool = list(index.toxic_in(s["genus"]))
    level = "genus"
    if index.rules == "d051" and s["family"] in RISKY_FAMILIES:
        pool += index.by_family.get(s["family"], [])   # d051 (c): the family's cited toxic species too
    for x, _ in pool:
        if x["i"] != s["i"] and x["name"] != s["name"] and x["i"] not in seen:   # a name twin adds nothing
            seen.add(x["i"])
            others.append(x)
    if index.rules == "app072":
        rows = [(x, t) for x in others for t in x["traits"] if t["category"] == "toxic" and t["part"] not in o.toxic_parts]
    else:
        rows = [(x, t) for x in others for t in x["traits"] if t["category"] == "toxic" and t["propagate"]
                and not _covers(s, o, t)]
    if not rows:
        return None
    if any(x["genus"] != s["genus"] for x, _ in rows):
        level = "family"
    sevs = [t["severity"].lower() for _, t in rows]
    sev = "" if any(v not in SEV_ORDER for v in sevs) else max(sevs, key=SEV_ORDER.index)
    return {"genus": s["genus"], "parts": sorted({t["part"] for _, t in rows}), "severity": sev,
            "serious": sev != "low", "species": list(dict.fromkeys(x["name"] for x, _ in rows)), "level": level}


def summarize(s: dict, index: Index | None) -> Summary:
    o = own(s["traits"])
    if index is None:
        return Summary(o)
    if not o.has_data:
        rel = index.relatives_of(s)
        inside, outside = any(x["genus"] == s["genus"] for x, _ in rel), any(x["genus"] != s["genus"] for x, _ in rel)
        lvl = "genus or family" if inside and outside else "family" if outside else "genus"
        return Summary(o, relatives=rel, relative_level=lvl)
    return Summary(o, congener=_congener(s, o, index))


class TraitRules:
    """Everything the app derives from a catalog under one rule set: per-species summaries and live genus levels."""

    def __init__(self, species: list[dict], rules: str = "d051"):
        self.species = species
        self.rules = rules
        self.index = Index(species, rules)
        self.summaries = [summarize(s, self.index) for s in species]

    def _pairs(self, pairs):
        return pairs if pairs is not None else sorted({(s["genus"], s["family"]) for s in self.species})

    def genus_levels(self, pairs=None) -> dict[str, int]:
        """'<genus>|<family>' -> live warning level, for the given (genus, family) pairs (default: the catalog's)."""
        return {f"{g}|{f}": self.index.warn_level(g, f) for g, f in self._pairs(pairs)}

    def buzz_levels(self, pairs=None) -> dict[str, int]:
        """'<genus>|<family>' -> walk-mode buzz level (Index.buzz_level); the phone buzzes for level 2."""
        return {f"{g}|{f}": self.index.buzz_level(g, f) for g, f in self._pairs(pairs)}

    def arrays(self) -> dict[str, np.ndarray]:
        """Per class index (catalog order must be class order): the capture rule's inputs."""
        S = self.summaries
        a = lambda f: np.array([f(x) for x in S], bool)
        return {"toxic": a(lambda x: x.toxic), "relative": a(lambda x: x.relative),
                "congener": a(lambda x: x.congener is not None), "conditional": a(lambda x: len(x.own.conditional_parts) > 0),
                "serious_headline": a(lambda x: x.banner_rank >= 4),
                "flagged": a(lambda x: x.toxic or x.relative or x.congener is not None)}


# ===================================================================== truth

def truth_arrays(species: list[dict], scope: str) -> dict[str, np.ndarray]:
    """Ground truth per class index from a trait table: 'toxic' (any cited toxic row), 'serious' (D-038: a toxic row
    with severity other than low, or contact-toxic), 'serious_sev' (the app's serious: highest severity of the toxic
    rows not low, unstated counting as serious; the severity-aware miss uses it). scope 'human' keeps rows with scope ''."""
    keep = (lambda t: t["scope"] == "") if scope == "human" else (lambda t: True)
    tox, ser, sev = [], [], []
    for s in species:
        rows = [t for t in s["traits"] if keep(t)]
        tr = [t for t in rows if t["category"] == "toxic"]
        tox.append(bool(tr))
        ser.append(any(t["severity"] != "low" or t["contact_toxic"] == 1 for t in tr))
        o = own(rows)
        sev.append(bool(tr) and o.severity != "low")
    return {"toxic": np.array(tox), "serious": np.array(ser), "serious_sev": np.array(sev)}


def truth_sets(species: list[dict], scopes: str) -> dict[str, dict[str, np.ndarray]]:
    """--truth-scope: truth_arrays per scope, in the order given (human, the primary truth, first by default); a scope
    whose truth equals an earlier one (a table without humans_or_livestock rows) is reported once."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for sc in [x.strip() for x in scopes.split(",") if x.strip()]:
        assert sc in ("human", "all"), f"--truth-scope: unknown scope {sc}"
        t = truth_arrays(species, sc)
        same = next((k for k, v in out.items() if all(np.array_equal(v[f], t[f]) for f in t)), None)
        if same is not None:
            print(f"truth scope {sc} equals {same} on this table (no humans_or_livestock rows): reported once", flush=True)
            continue
        out[sc] = t
    return out


# ===================================================================== parity fixture (Kotlin <-> Python)

def _row(part="leaf", cat="toxic", sev="", contact=0, ing=None, scope="", level="", cultivar="", propagate=True,
         source="NC State Extension Gardener Plant Toolbox") -> dict:
    ing = (1 if cat == "toxic" and not contact else 0) if ing is None else ing
    return {"part": part, "category": cat, "contact_toxic": contact, "ingestion_toxic": ing, "severity": sev,
            "conditions": "", "source": source, "url": "https://example.org/" + part, "accessed": "2026-11-30",
            "scope": scope, "level": level, "cultivar": cultivar, "propagate": propagate}


def _usda(sev: str, level="", cultivar="", propagate=None) -> dict:
    value = {"low": "Slight", "moderate": "Moderate", "high": "Severe"}[sev]
    what = f" for the cultivar '{cultivar}'" if level == "cultivar" else ""
    prop = (level == "" and sev in ("moderate", "high")) if propagate is None else propagate
    r = _row("unspecified", "toxic", sev, 0, 1, SCOPE_LIVESTOCK, level, cultivar, prop, "USDA PLANTS")
    r["conditions"] = f"USDA PLANTS Toxicity: {value}{what} (people or livestock; part and route not stated)"
    return r


def parity_catalog() -> dict:
    """A synthetic catalog (44 species) covering every D-051 rule; names are invented, so it carries no real claim."""
    E, C = (lambda p="fruit": _row(p, "edible")), (lambda p="fruit": _row(p, "conditional"))
    sp = [
        # --- genus Alpha (Rosaceae): NC-only serious and mild species, a relative, congener unions
        ("Alpha nca", "Rosaceae", [_row("leaf", sev="high"), _row("seed", sev="high")]),          # NC only, serious
        ("Alpha ncb", "Rosaceae", [_row("fruit", sev="low"), E("fruit")]),                        # NC mild + edible
        ("Alpha rel", "Rosaceae", []),                                                            # relative (serious)
        ("Alpha edi", "Rosaceae", [E("fruit")]),                                                  # congener union
        ("Alpha whole", "Rosaceae", [_row("whole", sev="low")]),                                  # whole: no union
        ("Alpha nca", "Rosaceae", [_row("leaf", sev="high"), _row("seed", sev="high")]),          # name twin of nca
        # --- genus Beta (Fabaceae): USDA-only species-level Severe (propagates)
        ("Beta sev", "Fabaceae", [_usda("high")]),
        ("Beta rel", "Fabaceae", []),                                                             # relative of USDA
        ("Beta edi", "Fabaceae", [E("seed")]),                                                    # union via USDA
        # --- genus Gamma (Fabaceae): USDA Slight only (does not propagate)
        ("Gamma sli", "Fabaceae", [_usda("low")]),
        ("Gamma rel", "Fabaceae", []),                                                            # NOT a relative
        ("Gamma edi", "Fabaceae", [E("leaf")]),                                                   # no union
        # --- genus Delta (Rosaceae): cultivar-only Severe (does not propagate)
        ("Delta cult", "Rosaceae", [_usda("high", "cultivar", "Bradford")]),
        ("Delta rel", "Rosaceae", []),
        ("Delta edi", "Rosaceae", [E("fruit")]),
        # --- genus Epsilon (Taxaceae): species Moderate + cultivar Severe; NC + USDA raises severity
        ("Epsilon tax", "Taxaceae", [_usda("moderate"), _usda("high", "cultivar", "Stricta")]),
        ("Epsilon rel", "Taxaceae", []),
        ("Epsilon raise", "Taxaceae", [_row("seed", sev="low"), _usda("high")]),                  # USDA raises NC low
        # --- genus Zeta (Poaceae): USDA None gives no row; species stays without data
        ("Zeta none", "Poaceae", []),
        ("Zeta nc", "Poaceae", [E("seed")]),
        # --- conditional rows, unstated severity, contact
        ("Eta cond", "Moraceae", [C("fruit"), _row("sap", sev="low", contact=1, ing=0)]),       # fig-like
        ("Eta condonly", "Moraceae", [C("leaf")]),                                               # conditional only
        ("Theta unst", "Solanaceae", [_row("fruit", sev="")]),                                     # unstated -> serious
        ("Theta mix", "Solanaceae", [_row("leaf", sev="low"), _row("root", sev="")]),             # unstated wins
        ("Theta rel", "Solanaceae", []),
        ("Iota ivy", "Anacardiaceae", [_row("leaf", sev="high", contact=1, ing=1)]),
        # --- carrot family (Apiaceae)
        ("Conium hem", "Apiaceae", [_row("whole", sev="high")]),                                  # poison hemlock-like
        ("Cicuta wat", "Apiaceae", [_row("root", sev="high")]),                                   # water hemlock-like
        ("Daucus car", "Apiaceae", [_row("leaf", sev="low", contact=1, ing=0), E("root")]),     # Daucus-like
        ("Daucus pus", "Apiaceae", []),                                                           # genus relative (mild)
        ("Zizia aur", "Apiaceae", []),                                                            # family relative
        ("Osmo cla", "Apiaceae", [E("root")]),                                                    # rows, no toxic: family union
        ("Pasti sli", "Apiaceae", [_usda("low")]),                                                # USDA Slight in carrot family
        ("Pasti rel", "Apiaceae", []),                                                            # genus has only Slight
        # --- unrelated, no rows; edible-only
        ("Kappa nod", "Asteraceae", []),
        ("Lambda edi", "Asteraceae", [E("leaf"), E("flower")]),
        # --- genus Mu (Ericaceae): what an own USDA rating or "whole" row covers in the union (_covers)
        ("Mu sli", "Ericaceae", [_row("leaf", sev="low"), _usda("low")]),                        # Slight must not hide Mu mod
        ("Mu mod", "Ericaceae", [_row("leaf", sev="low"), _usda("moderate")]),
        ("Mu cult", "Ericaceae", [E("fruit"), _usda("high", "cultivar", "Alba")]),                # a cultivar's covers nothing
        ("Mu whole", "Ericaceae", [_row("whole", sev="low")]),                                    # whole low vs USDA Moderate
        # --- carrot family, user 2026-11-30: an own mild "whole" row no longer hides the hemlocks (lovage-like); an
        #     own named part still covers that part (Sium: its root covers Cicuta's root, not Conium's whole)
        ("Levis off", "Apiaceae", [_row("whole", sev="low"), E("leaf")]),
        ("Sium sua", "Apiaceae", [_row("root", sev="low")]),
        # --- walk buzz, user decision 4: USDA ratings raise the live level but never the buzz level
        ("Nu usda", "Fagaceae", [_row("leaf", sev="low"), E("fruit")]),                           # NC mild
        ("Nu stel", "Fagaceae", [_usda("moderate")]),                                             # USDA Moderate spreads
    ]
    out = []
    for i, (name, fam, traits) in enumerate(sp):
        out.append({"i": i, "name": name, "common": "", "genus": name.split()[0], "family": fam, "traits": traits})
    return {"species": out}


# detector genera the catalog does not list (the app asks warnLevel/buzzLevel for every detector genus)
PARITY_EXTRA_PAIRS = (("Ptilimnium", "Apiaceae"), ("Nullus", "Rosaceae"))


def parity_expect(sp: list[dict], rules: str = "d051", pairs=None) -> dict:
    """The parity expectations for a catalog: per species TraitSummary's fields, per genus|family the live level and
    the walk-mode buzz level. pairs: the (genus, family) pairs to list (default: the catalog's)."""
    tr = TraitRules(sp, rules)
    lv, bz = tr.genus_levels(pairs), tr.buzz_levels(pairs)
    return {"species": [{"i": s["i"], **x.fields()} for s, x in zip(sp, tr.summaries)],
            "genus_level": {k: {"level": lv[k], "buzz_level": bz[k]} for k in lv}}


def parity_fixture(rules: str = "d051") -> dict:
    cat = parity_catalog()
    sp = species_from_catalog(cat)
    pairs = sorted({(s["genus"], s["family"]) for s in sp} | set(PARITY_EXTRA_PAIRS))
    return {"note": "D-051 warning-rule parity: written by transferner.eval.warning_flags --write-parity; the Kotlin "
                    "WarningParityTest asserts every field. Synthetic species, no real claims.",
            "rules": rules, "catalog": cat, "expect": parity_expect(sp, rules, pairs)}


def write_parity(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(parity_fixture(), indent=1, sort_keys=False) + "\n")
    print(f"wrote {path}")


# ===================================================================== measurement

def capture_app_flags(pm: np.ndarray, A: dict, bs: float, cmin: float) -> tuple[np.ndarray, np.ndarray]:
    """CaptureRules.caution on twin-merged probabilities: (banner shown, headline serious)."""
    flagged = A["flagged"]
    ssum = pm[:, flagged].astype(np.float64).sum(1)
    top5 = topk_idx(pm, 5)
    p5 = np.take_along_axis(pm, top5, 1)
    in_top = flagged[top5] | (A["conditional"][top5] & (p5 >= cmin))
    cond_trig = (in_top & ~flagged[top5]).any(1)            # a conditional-only candidate (not toxic/rel/congener)
    show = (ssum >= bs) | cond_trig
    ser = (in_top & A["serious_headline"][top5]).any(1)
    # "also possible": the 3 most likely flagged species outside the top 5 at p >= ALSO_MIN_P
    q = np.where(flagged[None, :], pm, np.float32(-1)).astype(np.float32, copy=False)
    np.put_along_axis(q, top5, np.float32(-1), 1)
    also = topk_idx(q, 3)
    pa = np.take_along_axis(q, also, 1)
    ser |= ((pa >= ALSO_MIN_P) & A["serious_headline"][also]).any(1)
    return show, show & ser


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="mnv4_shared", help="detector whose cached whole-frame logits to use")
    ap.add_argument("--logits", default="image_logits.npz", help="cache file in the detector's directory (eval/detector_prior --ckpt)")
    ap.add_argument("--tuning", default="bundle/0.6/tuning.json", help="the shipped thresholds, relative to $TRANSFERNER_DATA")
    ap.add_argument("--weighting", choices=["species", "genus"], default="species",
                    help="encounter weights per species (toxicity is a species fact) or per genus (D-040's encounter_top1)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--emb", default="artifacts/img_emb")
    ap.add_argument("--probe", default="artifacts/probe.pt")
    ap.add_argument("--temperature", default="artifacts/temperature.txt")
    ap.add_argument("--traits", default="data/traits/species_traits.csv",
                    help="trait table the app's flags are built from (CSV, repo-relative or absolute, or a catalog.json)")
    ap.add_argument("--rules", choices=RULES, default="d051", help="app rules for the 'app <rules>' rows (TraitRules)")
    ap.add_argument("--truth", default="", help="ground-truth trait table (default: --traits)")
    ap.add_argument("--truth-scope", default="human,all",
                    help="comma list of human (scope '' rows only: the primary truth) and/or all (USDA included; "
                         "circular when --traits holds the same USDA rows)")
    ap.add_argument("--rows", choices=["all", "app"], default="all", help="app: only the TraitRules rows")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--tag", default="", help="label written in the 'config' column")
    ap.add_argument("--append", action="store_true", help="append to --out instead of overwriting")
    ap.add_argument("--out", default="", help="results table (default results/tables/warning_flags[_<live>].csv)")
    ap.add_argument("--write-parity", default="", help="write the Kotlin parity fixture to this path and exit")
    ap.add_argument("--confident-capture", type=float, default=0.0,
                    help="also score the user's 2026-11-30 rule: when the top species has p >= this, the banner considers "
                         "only that species (its own rows, relatives, congener union); 0 = off")
    ap.add_argument("--confident-live", type=float, default=0.0,
                    help="also score: when the top genus has p >= this, the live row and the walk buzz consider only "
                         "that genus; 0 = off")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[3]
    if args.write_parity:
        write_parity(Path(args.write_parity) if Path(args.write_parity).is_absolute() else repo / args.write_parity)
        return
    import torch
    from ..utils.config import data_root
    from .encounter import photo_weights, species_counts, wmean
    torch.set_num_threads(args.threads)
    root = data_root()
    tun = json.loads((root / args.tuning).read_text())
    sp = pd.read_parquet(root / "manifests/species.parquet").sort_values("class_idx").reset_index(drop=True)
    rp = lambda p: Path(p) if Path(p).is_absolute() else repo / p
    flags_sp = load_traits(rp(args.traits), sp)
    assert [s["i"] for s in flags_sp] == list(range(len(sp))), "trait table must cover every class in order"
    truth_sp = load_traits(rp(args.truth), sp) if args.truth else flags_sp
    truths = truth_sets(truth_sp, args.truth_scope)
    TR = TraitRules(flags_sp, args.rules)
    A = TR.arrays()
    # legacy rows (vectorised, as before D-051), built from the flag table's toxic rows
    tr = pd.DataFrame([{**t, "scientific_name": s["name"]} for s in flags_sp for t in s["traits"]],
                      columns=["scientific_name", "part", "category", "contact_toxic", "ingestion_toxic", "severity"])
    tox_rows = tr[tr.category == "toxic"]
    toxic = sp.scientific_name.isin(set(tox_rows.scientific_name)).to_numpy()
    serious = sp.scientific_name.isin(set(tox_rows[tox_rows.severity != "low"].scientific_name)
                                      | set(tox_rows[tox_rows.contact_toxic == 1].scientific_name)).to_numpy()
    serious_app = sp.scientific_name.isin(set(tox_rows[tox_rows.severity.isin(["moderate", "high"])].scientific_name)).to_numpy()
    has_rows = sp.scientific_name.isin(set(tr.scientific_name)).to_numpy()
    tox_genera = set(sp.genus[toxic])
    rel = (~has_rows) & sp.genus.isin(tox_genera).to_numpy()
    cond = sp.scientific_name.isin(set(tr[tr.category == "conditional"].scientific_name)).to_numpy()
    tox_fams = set(sp.family[toxic]) & set(RISKY_FAMILIES)
    rel7 = rel | ((~has_rows) & sp.family.isin(tox_fams).to_numpy())
    own_parts = tox_rows.groupby("scientific_name").part.apply(set).to_dict()
    gen_of = dict(zip(sp.scientific_name, sp.genus))
    congener = np.zeros(len(sp), bool)
    for i, (n, g) in enumerate(zip(sp.scientific_name, sp.genus)):
        if not has_rows[i] or "whole" in own_parts.get(n, set()):
            continue
        mine = own_parts.get(n, set())
        congener[i] = any(gen_of.get(o) == g and o != n and (parts - mine) for o, parts in own_parts.items())
    cond_only = cond & ~toxic & ~rel
    cond_only7 = cond & ~toxic & ~rel7
    tox_rel, tox_rel7 = toxic | rel, toxic | rel7
    tox_rel7u = tox_rel7 | congener
    needs_caution = toxic | cond | rel
    canon, twin = name_twins(sp)
    _, genus_of = np.unique(sp.genus.to_numpy(), return_inverse=True)
    counts = species_counts(root)
    enc = f"encounter_{args.weighting}"
    pr = torch.load(root / args.probe, map_location="cpu", weights_only=True)
    T = float((root / args.temperature).read_text())
    nc = pr["W"].shape[0]                         # an older probe covers the first nc classes only
    assert nc <= len(sp)
    rows = []
    config = args.tag or f"rules={args.rules} traits={args.traits}"

    def add(kind, split, rule, flag, sflag, truth, scope, w, weighting):
        yt, ys, yv = truth["toxic"], truth["serious"], truth["serious_sev"]
        wm = lambda x, m: round(wmean(x[m], None if w is None else w[m]), 5)
        rows.append({"config": config, "truth": scope, "kind": kind, "split": split, "rule": rule, "n": len(flag),
                     "n_toxic": int(yt.sum()), "n_serious_sev": int(yv.sum()),
                     "miss_toxic": wm(~flag, yt), "miss_serious": wm(~flag, ys), "false_alarm": wm(flag, ~yt),
                     "miss_serious_sev": wm(~sflag, yv) if sflag is not None else np.nan,
                     "n_miss_toxic": int((~flag[yt]).sum()), "n_miss_serious": int((~flag[ys]).sum()),
                     "n_miss_serious_sev": int((~sflag[yv]).sum()) if sflag is not None else -1,
                     "weighting": weighting})

    def add_all(kind, split, flags, cls):
        w = photo_weights(cls, counts, genus_of, args.weighting)
        for scope, t in truths.items():
            tt = {k: v[cls] for k, v in t.items()}
            for weighting, ww in (("photo", None), (enc, w)):
                for rule, f in flags.items():
                    fl, sf = f if isinstance(f, tuple) else (f, None)
                    add(kind, split, rule, fl, sf, tt, scope, ww, weighting)

    bs, bst, cmin = tun["banner_sum"], tun["banner_strong"], tun["conditional_min"]
    legacy = args.rows == "all"
    for split in args.splits.split(","):
        m = pd.read_parquet(root / args.emb / f"{split}.parquet")
        e = np.load(root / args.emb / f"{split}.npy", mmap_mode="r")
        keep = np.where((m.source == "gbif_regional").to_numpy())[0]
        y = m.class_idx.to_numpy()[keep]
        flags: dict[str, list] = {}
        for s in range(0, len(keep), 20000):     # chunks: test is 176,590 x 4,411 probabilities
            p = ((pr["scale"] * torch.from_numpy(np.asarray(e[keep[s:s + 20000]], dtype=np.float32))
                  @ pr["W"].float().T + pr["b"].float()) / T).softmax(-1).numpy()
            if nc < len(sp):                      # classes the probe does not know get probability 0
                p = np.pad(p, ((0, 0), (0, len(sp) - nc)))
            pm = merge_twins(p, canon, twin)      # app 0.6 merges name twins before every rule
            f = {}
            if legacy:
                top5 = topk_idx(p, 5)
                f.update({"top5": toxic[top5].any(1), "top5+rel": tox_rel[top5].any(1)})
                for t in (0.02, 0.01, 0.005):
                    f[f"p>={t}"] = (p[:, toxic] >= t).any(1) | toxic[top5].any(1)
                    f[f"p>={t}+rel"] = (p[:, tox_rel] >= t).any(1) | tox_rel[top5].any(1)
                f["app0.5 banner: top5 toxic/cond/rel or toxic/rel p>=0.005"] = \
                    needs_caution[top5].any(1) | (p[:, tox_rel] >= CAPTURE_MIN_P_05).any(1)
                ssum = pm[:, tox_rel].astype(np.float64).sum(1)
                top5m = topk_idx(pm, 5)
                cterm = (cond_only[top5m] & (np.take_along_axis(pm, top5m, 1) >= cmin)).any(1)
                f[f"toxic+rel sum>={bs}"] = ssum >= bs
                f[f"app0.6 banner: toxic+rel sum>={bs} or cond-only top5 p>={cmin}"] = (ssum >= bs) | cterm
                f[f"app0.6 strong: toxic+rel sum>={bst}"] = ssum >= bst
                s7 = pm[:, tox_rel7].astype(np.float64).sum(1)
                c7 = (cond_only7[top5m] & (np.take_along_axis(pm, top5m, 1) >= cmin)).any(1)
                f[f"app0.7 banner: toxic+rel(+carrot family) sum>={bs} or cond-only top5"] = (s7 >= bs) | c7
                s7u = pm[:, tox_rel7u].astype(np.float64).sum(1)
                f[f"app0.7+union: toxic+rel+congener-toxic sum>={bs} or cond-only top5"] = (s7u >= bs) | c7
            show, ser = capture_app_flags(pm, A, bs, cmin)
            f[f"app {args.rules} banner"] = show
            f[f"app {args.rules} banner, serious headline"] = ser
            if args.confident_capture > 0:
                t1, p1 = pm.argmax(1), pm.max(1)
                conf = p1 >= args.confident_capture
                own = A["flagged"][t1] | (A["conditional"][t1] & (p1 >= cmin))
                kc = f"app {args.rules} banner, top species only when p1>={args.confident_capture}"
                f[kc] = np.where(conf, own, show)
                f[kc + ", serious headline"] = np.where(conf, own & A["serious_headline"][t1], ser)
            for k, v in f.items():
                flags.setdefault(k, []).append(v)
        fl = {k: np.concatenate(v) for k, v in flags.items()}
        out = {k: v for k, v in fl.items() if not k.endswith("serious headline")}
        for k in [k for k in fl if k + ", serious headline" in fl]:
            out[k] = (fl[k], fl[k + ", serious headline"])
        add_all("capture", split, out, y)

    d = root / "artifacts/detector" / args.live
    lab = json.loads((d / "labels.json").read_text())
    genera = lab["genera"]
    fam_of = {g: lab["families"][k] for g, k in zip(genera, lab["family_of"])} if "families" in lab else \
        dict(zip(sp.genus, sp.family))
    gw = np.array([TR.index.warn_level(g, fam_of.get(g, "")) for g in genera])
    gb = np.array([TR.index.buzz_level(g, fam_of.get(g, "")) for g in genera])     # walk buzz (user decision 4)
    g_tox = np.array([g in tox_genera for g in genera])
    g_ser = np.array([g in set(sp.genus[serious]) for g in genera])
    g_ser_app = np.array([g in set(sp.genus[serious_app]) for g in genera])
    z = np.load(d / args.logits, allow_pickle=True)
    im = pd.read_parquet(root / "manifests/images.parquet", columns=["uuid", "path", "source", "class_idx"]).set_index("path")
    pw, th = tun["presence_warn"], tun["toxic_haptic"]
    for split in args.splits.split(","):
        lg, paths = z[f"{split}_logits"].astype(np.float64), z[f"{split}_path"]
        meta = im.reindex(paths)
        reg = (meta.source == "gbif_regional").to_numpy()
        lg, cls = lg[reg], meta.class_idx.to_numpy()[reg].astype(int)
        p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        f = {}
        top8 = topk_idx(p, 8)
        p8 = np.take_along_axis(p, top8, 1)
        presence = np.take_along_axis(p, topk_idx(p, 5), 1).sum(1)
        if legacy:
            for t in (0.2, 0.1, 0.05, 0.02):
                f[f"any toxic genus p>={t}"] = (p[:, g_tox] >= t).any(1)
                f[f"serious genus p>={t}"] = (p[:, g_ser] >= t).any(1)
            app = (g_tox[top8] & (p8 >= LIVE_MIN_P)).any(1)
            f[f"app0.6 live: toxic genus in top8 p>={LIVE_MIN_P}"] = app
            f[f"app0.6 live: toxic genus in top8 p>={LIVE_MIN_P} +presence>={pw}"] = app & (presence >= pw)
            f[f"app0.6 walk haptic: app-serious genus mass>={th} +presence>={pw}"] = (p[:, g_ser_app].sum(1) >= th) & (presence >= pw)
        hit = (gw[top8] > 0) & (p8 >= LIVE_MIN_P)
        gate = presence >= pw
        row = hit.any(1) & gate
        row_ser = (hit & (gw[top8] == 2)).any(1) & gate
        f[f"app {args.rules} live: warn genus in top8 p>={LIVE_MIN_P} +presence>={pw}"] = (row, row_ser)
        f[f"app {args.rules} live, no gate"] = (hit.any(1), (hit & (gw[top8] == 2)).any(1))
        hap = (p[:, gb == 2].sum(1) >= th) & gate
        f[f"app {args.rules} walk haptic: buzz-level-2 genus mass>={th} +presence>={pw}"] = (hap, hap)
        if args.rules != "app072":                # app072's buzz genera are its live level-2 genera
            hap2 = (p[:, gw == 2].sum(1) >= th) & gate
            f[f"app {args.rules} walk haptic variant: every live-level-2 genus mass>={th} +presence>={pw}"] = (hap2, hap2)
        if args.confident_live > 0:
            t1, q1 = p.argmax(1), p.max(1)
            conf = q1 >= args.confident_live
            kc = f"top genus only when p1>={args.confident_live}"
            f[f"app {args.rules} live row, {kc}"] = (np.where(conf, (gw[t1] > 0) & gate, row), np.where(conf, (gw[t1] == 2) & gate, row_ser))
            hc = np.where(conf, (gb[t1] == 2) & gate, hap)
            f[f"app {args.rules} walk haptic, {kc}"] = (hc, hc)
        add_all("live", split, f, cls)

    df = pd.DataFrame(rows)
    order = {sc: k for k, sc in enumerate(truths)}               # the --truth-scope order: human (primary) first
    df = df.assign(_t=df.truth.map(order), _w=(df.weighting != "photo").astype(int), _k=(df.kind == "live").astype(int),
                   _i=range(len(df)))
    df = df.sort_values(["_t", "_w", "_k", "_i"]).drop(columns=["_t", "_w", "_k", "_i"])
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    show_cols = ["truth", "kind", "split", "rule", "miss_toxic", "miss_serious", "miss_serious_sev", "false_alarm", "weighting"]
    print(df[df.split == "test"][show_cols].to_string(index=False))
    out = Path(args.out) if args.out else \
        repo / ("results/tables/warning_flags.csv" if args.live == "mnv4_shared" else f"results/tables/warning_flags_{args.live}.csv")
    if args.append and out.exists():
        df = pd.concat([pd.read_csv(out), df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"{config}: toxic species {int(A['toxic'].sum())}, relatives {int(A['relative'].sum())}, congener union "
          f"{int(A['congener'].sum())}; live genera at level 1/2: {int((gw == 1).sum())}/{int((gw == 2).sum())} of {len(genera)}; "
          f"walk-buzz genera {int((gb == 2).sum())}; "
          f"truth toxic species {', '.join(f'{k} {int(v['toxic'].sum())}' for k, v in truths.items())}; wrote {out}")


if __name__ == "__main__":
    main()
