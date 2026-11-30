"""Second trait source (D-005, D-051): USDA PLANTS "Toxicity" ratings (Conservation Plant Characteristics).

  python -m transferner.data.traits_usda fetch    # match label species to USDA profiles, read PlantCharacteristics
  python -m transferner.data.traits_usda parse    # cached responses -> raw/usda_plants/usda_toxicity.csv
  (then python -m transferner.data.traits_build, which turns the ratings into species_traits.csv rows)

What the field is. The PLANTS Help Document defines Toxicity as "the relative toxicity of the plant to either humans or
livestock" on the scale None / Slight / Moderate / Severe, among characteristics that are "best viewed as
approximations". It names no part and no route, and it misses the worst wild forbs (poison ivy, water and poison
hemlock have no characteristics record) and rates several NC-State-high shrubs None (mountain laurel, nandina). So:
  - Slight/Moderate/Severe give one `toxic` row each (severity low/moderate/high), part `unspecified`,
    ingestion_toxic 1 and contact_toxic 0 (the existing toxic logic sees them; the app words them as "people or
    livestock; part and route not stated", from scope = humans_or_livestock), conditions quoting the field.
  - "None" never gives a row, never lowers another source's row and never reads as safe.
  - Only a species-level Moderate/Severe rating propagates (relatives, the congener union, the live genus level);
    Slight, cultivar-only and infraspecific-only ratings flag their own species only (propagate = False).

Matching is by USDA profile, never by bare name (synonym_guard; audit data_domain-02, D-051 review):
  - species 0-4410: the guarded symbol in data/traits/growth_habit.csv, replayed from growth_habit's cached
    PlantSearch/PlantProfile responses; the profile reached must carry exactly that symbol.
  - the 120 cultivated perennials (not in growth_habit.csv): growth_habit.lookup's rules (exact name, else a GBIF
    synonym that SynonymGuard accepts, usda_confirms allowed), each match logged to raw/usda_plants/perennial_matches.csv.
  - a rating record belongs to the label species it NAMES: its SynonymName when USDA filed it under a synonym
    (MEOF's Moderate is filed under "Melilotus alba"), else the profile's accepted name. When that name is another
    label species, the record is not this species' (rule (a) of synonym_guard applied on the accepted side:
    Rorippa laciniata does not take Cardamine concatenata's record through the shared symbol CACO26).
  - CultivarName marks a cultivar record (level `cultivar`): Pyrus calleryana's only rating is Severe for
    'Bradford', Taxus baccata is Moderate at species level and Severe for two cultivars. A cultivar record becomes
    its own row only when it is more toxic than the species-level rating (or there is none).
  - var./ssp. records of the label species (characteristicSearchResults) are used only when the species-level
    profile has no rating and the subtaxon is the autonym (Dalea candida var. candida, the species' nominate taxon);
    other subtaxa are different plants (Sambucus nigra ssp. cerulea is the western blue elderberry) and are only
    logged to raw/usda_plants/infraspecific.csv. Such rows cite the subtaxon's own page (level `infraspecific`).

Requests: plantsservices.sc.egov.usda.gov has no robots.txt and the PLANTS data are "not copyrighted and free for any
use" (Help Document). At most one request per 1.1 s with the User-Agent "transferner-research/0.1", retries with
backoff, a hard cap of 1,200 network requests (requests.tsv), and every response cached under
$TRANSFERNER_DATA/raw/usda_plants/cache/. Responses already cached by growth_habit (cache/http) or by the D-051 probe
(raw/traits_probe/usda/cache) are reused and cost nothing."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from ..utils.config import REPO, data_root
from ..utils.http import _cache_path, session
from .synonym_guard import SynonymGuard

API = "https://plantsservices.sc.egov.usda.gov/api/"
UA = "transferner-research/0.1"
CITE = "https://plants.usda.gov/plant-profile/{symbol}/characteristics"
SRC_USDA = "USDA PLANTS"
CURATOR_USDA = "auto:traits_usda"
SCOPE_USDA = "humans_or_livestock"
USDA_SEV = {"Slight": "low", "Moderate": "moderate", "Severe": "high"}      # "None" -> no row, never "safe"
ORDER = ["None", "Slight", "Moderate", "Severe"]
REQUEST_CAP = 1200
MIN_GAP = 1.1
RANK = re.compile(r"\b(?:var|ssp|subsp|f)\.\s")
FIRST_PERENNIAL = 4411                                    # data/extend_species.py: classes 4411-4530


def out_dir() -> Path:
    d = data_root() / "raw/usda_plants"
    (d / "cache").mkdir(parents=True, exist_ok=True)
    return d


def _key(url: str) -> str:
    return hashlib.sha1(f"GET {url} ".encode()).hexdigest()       # the D-051 probe's key (polite.py)


class Polite:
    """Cached GET with the D-051 request rules. A cached response (own cache, the probe's, or growth_habit's
    cache/http) costs nothing; a network request waits MIN_GAP, retries transport errors and 5xx with backoff
    (each attempt counts against REQUEST_CAP) and is logged to requests.tsv."""

    def __init__(self, offline: bool = False):
        self.d = out_dir()
        self.probe = data_root() / "raw/traits_probe/usda/cache"
        self.offline = offline
        self.log = self.d / "requests.tsv"
        self.n = sum(1 for _ in open(self.log)) if self.log.exists() else 0
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.last = 0.0
        self.new = 0

    def cached(self, url: str) -> dict | None:
        p = self.d / "cache" / f"{_key(url)}.json"
        if p.exists():
            return json.loads(p.read_text())
        q = self.probe / f"{_key(url)}.json"
        if q.exists():
            rec = json.loads(q.read_text())
            if rec.get("status") == 200:
                p.write_text(json.dumps(rec))                     # keep the evidence with this source
                return rec
        h = _cache_path(url, None)                               # growth_habit / utils.http cache (parsed JSON)
        if h.exists():
            data = json.loads(h.read_text())
            return {"url": url, "status": 200 if data is not None else 404, "text": json.dumps(data),
                    "fetched": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(h.stat().st_mtime)), "via": "cache/http"}
        return None

    def get(self, url: str) -> dict:
        rec = self.cached(url)
        if rec is not None:
            return rec
        if self.offline:
            return {"url": url, "status": "uncached", "text": "", "fetched": ""}
        for attempt in range(4):
            if self.n >= REQUEST_CAP:
                raise RuntimeError(f"USDA request cap {REQUEST_CAP} reached ({self.log})")
            wait = MIN_GAP - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            t0 = time.time()
            try:
                r = self.s.get(url, timeout=60)
                rec = {"url": url, "status": r.status_code, "text": r.text,
                       "fetched": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": round(time.time() - t0, 2)}
            except requests.RequestException as e:
                rec = {"url": url, "status": f"error:{type(e).__name__}", "text": "",
                       "fetched": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": round(time.time() - t0, 2)}
            self.n += 1
            self.new += 1
            with open(self.log, "a") as f:
                f.write(f"{rec['fetched']}\t{url}\t{rec['status']}\t{rec['secs']}\t{len(rec['text'])}\n")
            if isinstance(rec["status"], int) and rec["status"] < 500:
                (self.d / "cache" / f"{_key(url)}.json").write_text(json.dumps(rec))
                return rec
            time.sleep(2 ** (attempt + 1))                       # 2, 4, 8, 16 s
        return rec

    def json(self, url: str):
        rec = self.get(url)
        if rec.get("status") != 200 or not rec.get("text"):
            return None
        return json.loads(rec["text"])


# ---------------------------------------------------------------- names

def plain(name: str) -> str:
    """'<i>Cardamine concatenata</i> (Michx.) Sw.' -> 'Cardamine concatenata'; trinomials keep their rank word
    ('<i>Sambucus nigra</i> L. ssp. <i>cerulea</i> ...' -> 'Sambucus nigra ssp. cerulea')."""
    s = name or ""
    if "<i>" not in s:
        return s.split(" (")[0].strip()
    out = []
    for m in re.finditer(r"<i>(.*?)</i>|\b(var\.|ssp\.|subsp\.|f\.)\s+(?=<i>)", s):   # a rank word before an epithet
        out.append((m.group(1) or m.group(2)).strip())
    return " ".join(" ".join(out).split())


def binomial(name: str) -> str:
    w = plain(name).replace("×", " ").split()
    return " ".join(w[:2])


def is_infraspecific(name: str) -> bool:
    return bool(RANK.search(plain(name) + " "))


def name_key(name: str) -> str:
    """Binomial with the epithet's Latin ending dropped, so an orthographic variant matches ('Melilotus alba' and
    'Melilotus albus', 'officinale' and 'officinalis'). Used only among labels already matched to one USDA profile."""
    w = binomial(name).lower().split()
    return " ".join(w[:1] + [re.sub(r"(?:us|um|is|a|e)$", "", w[1])]) if len(w) >= 2 else " ".join(w)


def autonym(name: str) -> bool:
    """'Dalea candida var. candida' -> True: the subtaxon that holds the species' type."""
    w = plain(name).split()
    return len(w) >= 4 and w[-1] == w[1]


# ---------------------------------------------------------------- matching

MISAPPLIED = re.compile(r"\bauct\.|\bsensu\b|\bnon\b")


def misapplied(scientific_name: str) -> bool:
    """A USDA name whose authorship marks a misapplication or another author's concept, outside the italics:
    '<i>Cestrum parqui</i> auct. non L'Hér.' (USDA's CEPA18, which is Cestrum nocturnum), '<i>Iris sibirica</i>
    sensu Thunb., non L.'. Such a name is a different plant from the label of the same spelling."""
    return bool(MISAPPLIED.search(re.sub(r"<i>.*?</i>", " ", scientific_name or "")))


def lookup(pol: Polite, name: str, allow_misapplied: bool = True):
    """growth_habit.lookup: the PlantSearch hit whose plain name is this name, at species rank. With
    allow_misapplied False (the cultivated perennials, D-051 review) a misapplied name never matches: the first
    hit without 'auct.', 'sensu' or 'non' in its authorship is taken, and None when every hit is misapplied
    (Thymus serpyllum's only hit is 'auct. non L.', USDA's Thymus praecox ssp. arcticus)."""
    from .growth_habit import plain as gh_plain
    res = pol.json(API + "PlantSearch?searchText=" + name.replace(" ", "%20")) or []
    hits = [p for p in ((r.get("Plant") or {}) for r in res)
            if gh_plain(p.get("ScientificName", "")).lower() == name.lower() and p.get("Rank") in ("Species", None)]
    clean = [p for p in hits if not misapplied(p.get("ScientificName", ""))]
    if clean:
        return clean[0] if not allow_misapplied else hits[0]   # guarded labels: as growth_habit (the symbol decides)
    return hits[0] if hits and allow_misapplied else None


def profile(pol: Polite, symbol: str):
    """growth_habit.profile: the profile for a symbol, following AcceptedId when USDA lists the name as a synonym."""
    p = pol.json(API + "PlantProfile?symbol=" + symbol)
    if p and p.get("AcceptedId") and p.get("AcceptedId") != p.get("Id"):
        acc = pol.json(API + f"PlantProfile/{p['AcceptedId']}")
        if acc:
            return acc, True
    return p, False


def match_labels(pol: Polite, sp: pd.DataFrame) -> pd.DataFrame:
    """One row per label species: the USDA profile (id, symbol, accepted name) reached through the guarded symbol."""
    gh = pd.read_csv(REPO / "data/traits/growth_habit.csv", keep_default_na=False).set_index("class_idx")
    guard = SynonymGuard(sp)
    label_keys = {name_key(n) for n in sp.scientific_name}
    rows, per = [], []
    for r in sp.itertuples():
        base = {"class_idx": int(r.class_idx), "scientific_name": r.scientific_name,
                "gbif_taxon_key": int(r.gbif_taxon_key), "usda_symbol": "", "usda_id": None, "usda_name": "",
                "match": "none", "has_characteristics": False}
        if r.class_idx < FIRST_PERENNIAL:
            g = gh.loc[r.class_idx] if r.class_idx in gh.index else None
            if g is None or not g.usda_symbol:
                rows.append(base)
                continue
            via = g.match.split(" -> ")[0]
            searched = r.scientific_name if via == "name" else via.removeprefix("synonym ").strip()
            hit = lookup(pol, searched)
            p, _ = profile(pol, hit["Symbol"]) if hit else (pol.json(API + "PlantProfile?symbol=" + g.usda_symbol), False)
            if not p or p.get("Symbol") != g.usda_symbol:        # the guarded symbol is the key, never a name
                p, _ = profile(pol, g.usda_symbol)
            if not p or p.get("Symbol") != g.usda_symbol:
                rows.append({**base, "match": f"unresolved guarded symbol {g.usda_symbol}"})
                continue
            rows.append({**base, "usda_symbol": p["Symbol"], "usda_id": int(p["Id"]),
                         "usda_name": plain(p.get("ScientificName", "")), "match": g.match,
                         "has_characteristics": bool(p.get("HasCharacteristics"))})
            continue
        # cultivated perennials: growth_habit's rules, with the guard, logged. Misapplied names never match
        # (lookup allow_misapplied=False), and a profile whose accepted name is ANOTHER label species is rejected
        # (synonym_guard rule (a) at match time): Cestrum parqui must not reach Cestrum nocturnum's CENO through
        # 'Cestrum parqui auct. non', nor Brugmansia arborea reach Brugmansia candida's BRCA31.
        from .growth_habit import usda_confirms
        hit, via = lookup(pol, r.scientific_name, allow_misapplied=False), "name"
        if hit is None:
            for s in list(r.synonyms if r.synonyms is not None else [])[:5]:
                s2 = " ".join(str(s).split()[:2])
                if s2.lower() == r.scientific_name.lower() or (h := lookup(pol, s2, allow_misapplied=False)) is None:
                    continue
                p, _ = profile(pol, h["Symbol"])
                if guard.reject(r.gbif_taxon_key, r.scientific_name, s2,
                                source_confirms=usda_confirms(h, p or {}, r.gbif_taxon_key, r.scientific_name, s2)):
                    continue
                hit, via = h, f"synonym {s2}"
                break
        out = dict(base)
        if hit is not None:
            p, followed = profile(pol, hit["Symbol"])
            acc = plain(p.get("ScientificName", "")) if p else ""
            other = name_key(acc) in label_keys - {name_key(r.scientific_name)} if acc else False
            if p and other:
                out["match"] = f"rejected: {via} -> {p.get('Symbol', '')} {acc}, another label species"
                guard.log.append({"gbif_taxon_key": int(r.gbif_taxon_key), "scientific_name": r.scientific_name,
                                  "synonym": f"USDA {hit.get('Symbol', '')} -> {p.get('Symbol', '')}",
                                  "reason": f"USDA accepted name {acc} is another label species (rule (a))"})
            elif p:
                out.update(usda_symbol=p.get("Symbol", ""), usda_id=int(p["Id"]), usda_name=acc,
                           match=via + (" -> accepted" if followed else ""),
                           has_characteristics=bool(p.get("HasCharacteristics")))
        rows.append(out)
        per.append(out)
        print(f"perennial {r.scientific_name}: {out['match']} {out['usda_symbol']} {out['usda_name']}", flush=True)
    pd.DataFrame(per).to_csv(out_dir() / "perennial_matches.csv", index=False)
    pd.DataFrame(guard.log, columns=["gbif_taxon_key", "scientific_name", "synonym", "reason"]).to_csv(
        out_dir() / "perennial_synonym_rejections.csv", index=False)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- characteristics

def bulk(pol: Polite) -> tuple[list[dict], dict[int, set[str]]]:
    plants = pol.json(API + "characteristicSearchResults") or []
    filt = pol.json(API + "characteristicSearchFilterResults") or []
    tox: dict[int, set[str]] = {}
    for f in filt:
        if f["name"] == "Toxicity":
            for x in f["filters"]:
                for i in x["plantIds"]:
                    tox.setdefault(int(i), set()).add(x["display"])
    return plants, tox


def toxicity_records(chars: list[dict] | None) -> list[dict]:
    """PlantCharacteristics/{id} -> its Toxicity records: value, cultivar ('' at species level), synonym name."""
    out = []
    for c in chars or []:
        if c.get("PlantCharacteristicName") != "Toxicity":
            continue
        out.append({"value": c.get("PlantCharacteristicValue") or "", "cultivar": (c.get("CultivarName") or "").strip(),
                    "record_name": plain(c.get("SynonymName") or "")})
    return out


def fetch(offline: bool = False, verify_all: bool = True) -> None:
    session().headers["User-Agent"] = UA            # GBIF strict matches for the perennials' synonyms (SynonymGuard)
    pol = Polite(offline)
    root = data_root()
    sp = pd.read_parquet(root / "manifests/species.parquet").sort_values("class_idx").reset_index(drop=True)
    m = match_labels(pol, sp)
    m.to_csv(out_dir() / "matches.csv", index=False)
    plants, tox = bulk(pol)
    with_char = {int(p["id"]) for p in plants}
    ids = sorted({int(i) for i, h in zip(m.usda_id, m.has_characteristics) if pd.notna(i) and (h or int(i) in with_char)})
    rated = [i for i in ids if tox.get(i, set()) - {"None"}]
    # infraspecific records of matched profiles (characteristicSearchResults lists var./ssp. as their own plants)
    names = set(m.usda_name.map(binomial)) - {""}
    infra = [p for p in plants if is_infraspecific(p["scientificNameWithoutAuthor"])
             and binomial(p["scientificNameWithoutAuthor"]) in names and int(p["id"]) not in set(ids)]
    infra_rated = [int(p["id"]) for p in infra if tox.get(int(p["id"]), set()) - {"None"}]
    todo = (ids if verify_all else rated) + infra_rated
    print(f"label species matched to a USDA profile: {int(m.usda_id.notna().sum())}; with characteristics {len(ids)}; "
          f"rated above None in the bulk list {len(rated)}; infraspecific records {len(infra)} ({len(infra_rated)} rated); "
          f"PlantCharacteristics to read {len(todo)} (requests so far {pol.n})", flush=True)
    for k, i in enumerate(todo):
        pol.get(API + f"PlantCharacteristics/{i}")
        if k % 100 == 0:
            print(f"  {k}/{len(todo)} PlantCharacteristics (network requests this run {pol.new}, total {pol.n})", flush=True)
    for i in infra_rated:
        pol.get(API + f"PlantProfile/{i}")
    print(f"done: {pol.new} network requests this run, {pol.n} in total (cap {REQUEST_CAP})", flush=True)


def parse() -> pd.DataFrame:
    """Cached responses -> raw/usda_plants/usda_toxicity.csv: one row per (label species, Toxicity record) the
    label species owns, None included (traits_build drops them; trait_conflicts reads them).

    Ownership: the labels matched to one USDA profile share its records, except that a record NAMING a species
    (its SynonymName, else the profile's accepted name) belongs only to the matched label whose name that is (else
    whose GBIF synonym it is), and to none of them when it names another label species (synonym_guard rule (a)).
    Names compare by name_key (orthographic variants); an infraspecific name (USDA's accepted Sambucus nigra ssp.
    canadensis for the label Sambucus canadensis) is the matched label's own taxon, not the binomial's."""
    pol = Polite(offline=True)
    d = out_dir()
    root = data_root()
    m = pd.read_csv(d / "matches.csv", keep_default_na=False)
    m["usda_id"] = pd.to_numeric(m.usda_id, errors="coerce")
    sp = pd.read_parquet(root / "manifests/species.parquet")
    names_of = {r.scientific_name: {r.scientific_name} | {" ".join(str(s).split()[:2]) for s in
                                                          (r.synonyms if r.synonyms is not None else [])}
                for r in sp.itertuples()}
    label_keys = {name_key(n) for n in sp.scientific_name}
    syn_keys = {n: {name_key(x) for x in v} for n, v in names_of.items()}
    plants, tox = bulk(pol)
    by_bin: dict[str, list[dict]] = {}
    for p in plants:
        if is_infraspecific(p["scientificNameWithoutAuthor"]):
            by_bin.setdefault(binomial(p["scientificNameWithoutAuthor"]), []).append(p)
    rows, infra_log, rejected = [], [], []
    mm = m[m.usda_id.notna()]
    for i, grp in mm.groupby(mm.usda_id.astype(int)):
        i = int(i)
        rec = pol.get(API + f"PlantCharacteristics/{i}")
        if rec.get("status") != 200 and tox.get(i, set()) - {"None"}:
            for r in grp.itertuples():
                rejected.append({"scientific_name": r.scientific_name, "usda_symbol": r.usda_symbol, "usda_id": i,
                                 "reason": f"PlantCharacteristics not read ({rec.get('status')}); bulk {sorted(tox[i])}"})
        accessed = rec.get("fetched", "")[:10]
        recs = toxicity_records(json.loads(rec["text"])) if rec.get("status") == 200 else []
        mapped = list(dict.fromkeys(grp.scientific_name))
        usda_name = grp.usda_name.iloc[0]
        owned: dict[str, list[dict]] = {n: [] for n in mapped}
        for t in recs:
            full = t["record_name"] or usda_name
            infra_name = is_infraspecific(full)
            key = name_key(full)
            owners = [] if infra_name else [n for n in mapped if name_key(n) == key]
            owners = owners or ([] if infra_name else [n for n in mapped if key in syn_keys.get(n, set())])
            if not owners and not infra_name and key in label_keys - {name_key(n) for n in mapped}:
                for n in mapped:
                    rejected.append({"scientific_name": n, "usda_symbol": grp.usda_symbol.iloc[0], "usda_id": i,
                                     "reason": f"record {t['value']}{' cultivar ' + t['cultivar'] if t['cultivar'] else ''} "
                                               f"names another label species ({t['record_name'] or usda_name})"})
                continue
            for n in mapped:
                if owners and n not in owners:
                    rejected.append({"scientific_name": n, "usda_symbol": grp.usda_symbol.iloc[0], "usda_id": i,
                                     "reason": f"record {t['value']}{' cultivar ' + t['cultivar'] if t['cultivar'] else ''} "
                                               f"names {owners[0]} ({t['record_name'] or usda_name}), which shares the symbol"})
            for n in owners or mapped:
                owned[n].append(t)
        for r in grp.drop_duplicates("scientific_name").itertuples():
            mine = owned[r.scientific_name]
            for t in mine:
                rows.append({"scientific_name": r.scientific_name, "gbif_taxon_key": r.gbif_taxon_key,
                             "class_idx": r.class_idx, "label_symbol": r.usda_symbol, "cite_symbol": r.usda_symbol,
                             "usda_id": i, "usda_name": r.usda_name, "record_name": t["record_name"],
                             "level": "cultivar" if t["cultivar"] else "", "cultivar": t["cultivar"], "value": t["value"],
                             "match": r.match, "accessed": accessed})
            species_rated = any(t["value"] in USDA_SEV and not t["cultivar"] for t in mine)
            if is_infraspecific(r.usda_name):
                continue                                   # the label's own profile is already a subtaxon
            for p in by_bin.get(binomial(r.usda_name), []):
                j = int(p["id"])
                vals = tox.get(j, set())
                if not vals - {"None"}:
                    continue
                name = p["scientificNameWithoutAuthor"]
                prec = pol.get(API + f"PlantCharacteristics/{j}")
                sub = toxicity_records(json.loads(prec["text"])) if prec.get("status") == 200 else []
                sub = [t for t in sub if t["value"] in USDA_SEV and not t["cultivar"]]
                use = (not species_rated) and autonym(name) and bool(sub)
                infra_log.append({"scientific_name": r.scientific_name, "subtaxon": name, "symbol": p["symbol"],
                                  "usda_id": j, "values": ";".join(t["value"] for t in sub) or ";".join(sorted(vals)),
                                  "species_level_rated": species_rated, "autonym": autonym(name), "used": use})
                for t in sub if use else []:
                    rows.append({"scientific_name": r.scientific_name, "gbif_taxon_key": r.gbif_taxon_key,
                                 "class_idx": r.class_idx, "label_symbol": r.usda_symbol, "cite_symbol": p["symbol"],
                                 "usda_id": j, "usda_name": name, "record_name": name, "level": "infraspecific",
                                 "cultivar": "", "value": t["value"], "match": r.match, "accessed": prec["fetched"][:10]})
    cols = ["scientific_name", "gbif_taxon_key", "class_idx", "label_symbol", "cite_symbol", "usda_id", "usda_name",
            "record_name", "level", "cultivar", "value", "match", "accessed"]
    df = pd.DataFrame(rows, columns=cols).drop_duplicates(["scientific_name", "usda_id", "level", "cultivar", "value"])
    df = df.sort_values(["scientific_name", "level", "cultivar", "value"]).reset_index(drop=True)
    df.to_csv(d / "usda_toxicity.csv", index=False)
    pd.DataFrame(infra_log).to_csv(d / "infraspecific.csv", index=False)
    pd.DataFrame(rejected).drop_duplicates().to_csv(d / "rejected.csv", index=False)
    v = df[df.value.isin(USDA_SEV)]
    print(f"Toxicity records owned by label species: {len(df)} ({df.value.value_counts().to_dict()}); above None {len(v)} "
          f"on {v.scientific_name.nunique()} species (levels {v.level.replace('', 'species').value_counts().to_dict()}); "
          f"infraspecific logged {len(infra_log)}, used {sum(x['used'] for x in infra_log)}; rejected {len(rejected)} "
          f"-> {d}", flush=True)
    return df


# ---------------------------------------------------------------- rows

def usda_rows(u: pd.DataFrame, common: dict[int, str]) -> list[dict]:
    """species_traits.csv rows (traits_build.COLS + the D-051 fields) from parse()'s table.

    Per species: the species-level rating (or the autonym's when the species has none) gives one row; a cultivar
    rating gives its own row only when it is more toxic than the species-level one. propagate is True only for a
    species-level Moderate or Severe rating."""
    rows = []
    u = u[u.value.isin(USDA_SEV)].copy()
    for name, g in u.groupby("scientific_name", sort=True):
        sp_level = g[g.level != "cultivar"]
        best = max((ORDER.index(v) for v in sp_level.value), default=0)
        for t in g.sort_values(["level", "cultivar"]).itertuples():
            if t.level == "cultivar" and ORDER.index(t.value) <= best:
                continue
            what = (f" for the cultivar '{t.cultivar}'" if t.level == "cultivar" else
                    f" for {t.record_name}" if t.level == "infraspecific" else "")
            filed = f"; USDA filed the rating under {t.record_name}" if t.record_name and t.level == "" else ""
            rows.append({
                "scientific_name": name, "gbif_taxon_key": int(t.gbif_taxon_key),
                "common_name": common.get(int(t.gbif_taxon_key), ""), "part": "unspecified", "category": "toxic",
                "contact_toxic": 0, "ingestion_toxic": 1, "ingestion_severity": USDA_SEV[t.value],
                "conditions": f"USDA PLANTS Toxicity: {t.value}{what} (people or livestock; part and route not stated)",
                "source_name": SRC_USDA, "source_url": CITE.format(symbol=t.cite_symbol), "accessed": t.accessed,
                "curator": CURATOR_USDA,
                "notes": ("USDA rates relative toxicity to humans or livestock, as an approximation, and names no part or route"
                          + filed + (f"; matched as {t.match}" if t.match not in ("name", "") else "")),
                "scope": SCOPE_USDA, "level": t.level, "cultivar": t.cultivar,
                "propagate": bool(t.level == "" and t.value in ("Moderate", "Severe"))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "parse"])
    ap.add_argument("--offline", action="store_true", help="fetch: use cached responses only")
    ap.add_argument("--rated-only", action="store_true",
                    help="fetch: read PlantCharacteristics only where the bulk list rates above None")
    args = ap.parse_args()
    if args.step == "fetch":
        fetch(offline=args.offline, verify_all=not args.rated_only)
    else:
        parse()


if __name__ == "__main__":
    main()
