"""D-051 second trait sources and warning rules (run: .venv/bin/python -m pytest -q tests/test_traits_sources.py).

CPU only. The parsing, merge-rule, monotone and parity tests use inline fixtures and need no data; the tests on the
built table (every USDA row cites its own species' symbol; the table never weakens a warning against bundle 0.8)
read the repo's data/traits/ files and, where noted, $TRANSFERNER_DATA, and skip when that is not there."""
import json
import os
import re
from pathlib import Path

import pandas as pd
import pytest

from transferner.data import traits_build as tb
from transferner.data import traits_usda as tu
from transferner.eval import warning_flags as wf

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TRANSFERNER_DATA", "/models/ml/transferner"))

# PlantCharacteristics/{id} Toxicity records as USDA returned them (raw/usda_plants/cache, fetched 2026-11-29/30):
# 90730 Pyrus calleryana, 15633 Taxus baccata, 81248 Melilotus officinalis (MEOF), 61088 Fagopyrum esculentum,
# 83120 Trifolium pratense (cultivars trimmed to two).
CHARS = {
    90730: [{"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Severe", "CultivarName": "Bradford", "SynonymName": None}],
    15633: [{"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Moderate", "CultivarName": None, "SynonymName": None},
            {"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Severe", "CultivarName": "Rapendens", "SynonymName": None},
            {"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Severe", "CultivarName": "Stricta", "SynonymName": None},
            {"PlantCharacteristicName": "Palatable Human", "PlantCharacteristicValue": "No", "CultivarName": None, "SynonymName": None}],
    81248: [{"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Moderate", "CultivarName": None, "SynonymName": None},
            {"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Moderate", "CultivarName": None,
             "SynonymName": "<i>Melilotus alba</i> Medikus, orth. var. "}],
    61088: [{"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Severe", "CultivarName": None, "SynonymName": None}],
    83120: [{"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "None", "CultivarName": "Arlington", "SynonymName": None},
            {"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Slight", "CultivarName": None, "SynonymName": None},
            {"PlantCharacteristicName": "Toxicity", "PlantCharacteristicValue": "Slight", "CultivarName": "Kenland", "SynonymName": None}],
}


def _table(name, key, symbol, recs, level_of=None):
    return [{"scientific_name": name, "gbif_taxon_key": key, "class_idx": 0, "label_symbol": symbol, "cite_symbol": symbol,
             "usda_id": 0, "usda_name": name, "record_name": r["record_name"], "level": "cultivar" if r["cultivar"] else "",
             "cultivar": r["cultivar"], "value": r["value"], "match": "name", "accessed": "2026-11-29"} for r in recs]


# ----------------------------------------------------------------------------------------- USDA parsing

def test_names_and_records():
    assert tu.plain("<i>Cardamine concatenata</i> (Michx.) Sw.") == "Cardamine concatenata"
    assert tu.plain("<i>Sambucus nigra</i> L. ssp. <i>cerulea</i> (Raf.) Bolli") == "Sambucus nigra ssp. cerulea"
    assert tu.binomial("<i>Sambucus nigra</i> L. ssp. <i>cerulea</i> (Raf.) Bolli") == "Sambucus nigra"
    assert tu.is_infraspecific("Dalea candida var. candida") and not tu.is_infraspecific("Dalea candida")
    assert tu.autonym("Dalea candida var. candida") and not tu.autonym("Sambucus nigra ssp. cerulea")
    r = tu.toxicity_records(CHARS[81248])
    assert [x["record_name"] for x in r] == ["", "Melilotus alba"]
    assert [x["cultivar"] for x in tu.toxicity_records(CHARS[15633])] == ["", "Rapendens", "Stricta"]   # Palatable dropped


def test_usda_rows_follow_the_spec():
    u = pd.DataFrame(_table("Pyrus calleryana", 1, "PYCA80", tu.toxicity_records(CHARS[90730]))
                     + _table("Taxus baccata", 2, "TABA", tu.toxicity_records(CHARS[15633]))
                     + _table("Fagopyrum esculentum", 3, "FAES", tu.toxicity_records(CHARS[61088]))
                     + _table("Trifolium pratense", 4, "TRPR2", tu.toxicity_records(CHARS[83120])))
    rows = pd.DataFrame(tu.usda_rows(u, {}))
    assert set(rows.source_name) == {"USDA PLANTS"} and set(rows.part) == {"unspecified"}
    assert set(rows.category) == {"toxic"} and set(rows.ingestion_toxic) == {1} and set(rows.contact_toxic) == {0}
    assert set(rows.scope) == {"humans_or_livestock"}
    by = {(r.scientific_name, r.cultivar): r for r in rows.itertuples()}
    # Bradford pear: cultivar-only Severe -> its own row, high, does not propagate
    b = by[("Pyrus calleryana", "Bradford")]
    assert (b.level, b.ingestion_severity, b.propagate) == ("cultivar", "high", False)
    assert b.conditions == ("USDA PLANTS Toxicity: Severe for the cultivar 'Bradford' (people or livestock; part and "
                            "route not stated)")
    # yew: species Moderate propagates; the two Severe cultivars are separate, non-propagating rows
    assert by[("Taxus baccata", "")].propagate and by[("Taxus baccata", "")].ingestion_severity == "moderate"
    assert {c for n, c in by if n == "Taxus baccata"} == {"", "Rapendens", "Stricta"}
    assert not by[("Taxus baccata", "Stricta")].propagate
    # buckwheat: species-level Severe -> high, propagates; the conditions quote the field
    f = by[("Fagopyrum esculentum", "")]
    assert (f.ingestion_severity, f.propagate) == ("high", True)
    assert f.conditions == "USDA PLANTS Toxicity: Severe (people or livestock; part and route not stated)"
    assert f.source_url == "https://plants.usda.gov/plant-profile/FAES/characteristics"
    # red clover: species Slight (low, no propagation); 'Kenland' Slight is no more toxic -> no extra row;
    # 'Arlington' None -> no row
    assert [c for n, c in by if n == "Trifolium pratense"] == [""]
    assert (by[("Trifolium pratense", "")].ingestion_severity, by[("Trifolium pratense", "")].propagate) == ("low", False)


def test_none_never_makes_a_row():
    u = pd.DataFrame(_table("Kalmia latifolia", 5, "KALA", [{"value": "None", "cultivar": "", "record_name": ""}]))
    assert tu.usda_rows(u, {}) == []


def test_misapplied_names_never_match_a_perennial():
    """USDA lists misapplied names under the same plain name ('Cestrum parqui auct. non L'Hér.' is CEPA18, which
    leads to Cestrum nocturnum's CENO); the cultivated perennials must take the hit without 'auct.', 'sensu' or
    'non', or none."""
    assert tu.misapplied("<i>Cestrum parqui</i> auct. non L'Hér.")
    assert tu.misapplied("<i>Iris sibirica</i> sensu Thunb., non L.")
    assert not tu.misapplied("<i>Cestrum parqui</i> L'Hér.") and not tu.misapplied("<i>Melilotus alba</i> Medikus, orth. var. ")
    assert not tu.misapplied("<i>Nonea lutea</i> (Desr.) DC.")           # 'non' inside the italics is an epithet

    class Fake:
        def __init__(self, hits):
            self.hits = hits

        def json(self, url):
            return [{"Plant": {"Symbol": s, "ScientificName": n, "Rank": "Species"}} for s, n in self.hits]

    cp = Fake([("CEPA18", "<i>Cestrum parqui</i> auct. non L'Hér."), ("CEPA9", "<i>Cestrum parqui</i> L'Hér.")])
    assert tu.lookup(cp, "Cestrum parqui", allow_misapplied=False)["Symbol"] == "CEPA9"
    assert tu.lookup(cp, "Cestrum parqui")["Symbol"] == "CEPA18"         # guarded labels: as before (the symbol decides)
    ts = Fake([("THSE", "<i>Thymus serpyllum</i> auct. non L.")])
    assert tu.lookup(ts, "Thymus serpyllum", allow_misapplied=False) is None


def test_every_usda_row_cites_its_own_species_symbol():
    """The probe cited Heracleum's page (HEMA80) for 7 other species and left one symbol empty; never again."""
    tr = pd.read_csv(REPO / "data/traits/species_traits.csv", keep_default_na=False)
    us = tr[tr.source_name == tu.SRC_USDA]
    if us.empty:
        pytest.skip("no USDA rows in the table yet")
    gh = pd.read_csv(REPO / "data/traits/growth_habit.csv", keep_default_na=False)
    own = dict(zip(gh.scientific_name, gh.usda_symbol))
    mp = DATA / "raw/usda_plants/matches.csv"
    if mp.exists():                                   # the cultivated perennials are not in growth_habit.csv
        m = pd.read_csv(mp, keep_default_na=False)
        own.update({n: s for n, s in zip(m.scientific_name, m.usda_symbol) if n not in own})
    url = re.compile(r"^https://plants\.usda\.gov/plant-profile/([A-Z0-9]+)/characteristics$")
    infra = DATA / "raw/usda_plants/usda_toxicity.csv"
    sub = pd.read_csv(infra, keep_default_na=False) if infra.exists() else None
    checked = 0
    for r in us.itertuples():
        m = url.match(r.source_url)
        assert m, f"{r.scientific_name}: bad USDA url {r.source_url!r}"
        sym = m.group(1)
        if r.level == "infraspecific":                # the autonym's own page; it must be that species' subtaxon
            assert re.search(rf"for {re.escape(r.scientific_name)} (var|ssp|subsp)\. ", r.conditions), r.conditions
            if sub is not None:
                s = sub[(sub.scientific_name == r.scientific_name) & (sub.level == "infraspecific")]
                assert sym in set(s.cite_symbol) and set(s.label_symbol) == {own.get(r.scientific_name)}
            continue
        if r.scientific_name not in own:
            continue                                  # a perennial without the data folder: cannot check here
        assert sym == own[r.scientific_name], f"{r.scientific_name} cites {sym}, its guarded symbol is {own[r.scientific_name]}"
        checked += 1
    assert checked >= 0.9 * len(us)


def test_usda_citations_against_usda_own_names():
    """Independent of the builder's matches.csv: the cited symbol's entry in USDA's own bulk list (the cached raw
    characteristicSearchResults) must be the label species (its name or a GBIF synonym from species.parquet), not a
    misapplied name and not another label species, unless USDA filed the rating under a synonym naming the label
    (MEOF's Moderate filed under 'Melilotus alba' is Melilotus albus')."""
    sp_path = DATA / "manifests/species.parquet"
    pol = tu.Polite(offline=True) if (DATA / "raw/usda_plants").exists() else None
    plants = pol.json(tu.API + "characteristicSearchResults") if pol else None
    if not plants or not sp_path.exists():
        pytest.skip("needs $TRANSFERNER_DATA (raw/usda_plants cache, species.parquet)")
    tr = pd.read_csv(REPO / "data/traits/species_traits.csv", keep_default_na=False)
    us = tr[tr.source_name == tu.SRC_USDA]
    sp = pd.read_parquet(sp_path)
    keys = {r.scientific_name: {tu.name_key(r.scientific_name)} | {tu.name_key(" ".join(str(x).split()[:2]))
                                                                     for x in (r.synonyms if r.synonyms is not None else [])}
            for r in sp.itertuples()}
    label_of = {tu.name_key(n): n for n in sp.scientific_name}
    by_sym = {p["symbol"]: p for p in plants}
    for r in us.itertuples():
        sym = r.source_url.split("/")[-2]
        p = by_sym.get(sym)
        assert p is not None, f"{r.scientific_name}: cited {sym} has no characteristics entry"
        assert not tu.misapplied(p["scientificName"]), (r.scientific_name, sym, p["scientificName"])
        k = tu.name_key(p["scientificNameWithoutAuthor"])
        other = label_of.get(k) not in (None, r.scientific_name)
        if k in keys[r.scientific_name] and not other:
            continue
        filed = re.search(r"USDA filed the rating under ([^;]+)", r.notes)
        syns = {tu.name_key(x["scientificNameWithoutAuthor"]): x for x in p.get("synonyms") or []}
        assert filed and tu.name_key(filed.group(1)) in syns and tu.name_key(filed.group(1)) in keys[r.scientific_name], \
            f"{r.scientific_name} cites {sym} ({p['scientificNameWithoutAuthor']})"
        assert not tu.misapplied(syns[tu.name_key(filed.group(1))]["scientificName"])


# ----------------------------------------------------------------------------------------- merge rules

def _rows(*rows):
    base = {c: "" for c in tb.COLS}
    out = []
    for r in rows:
        d = {**base, **tb.DEFAULTS, "contact_toxic": 0, "ingestion_toxic": 0, **r}
        out.append(d)
    return pd.DataFrame(out, columns=tb.COLS)


def test_cross_source_conditional_and_undo():
    t = _rows({"scientific_name": "Acer rubrum", "part": "sap", "category": "edible", "source_name": tb.SRC_NCSU,
               "curator": "auto:traits_ncsu"},
              {"scientific_name": "Acer rubrum", "part": "unspecified", "category": "toxic", "ingestion_toxic": 1,
               "ingestion_severity": "low", "source_name": tu.SRC_USDA, "curator": tu.CURATOR_USDA,
               "scope": tu.SCOPE_USDA, "propagate": False},
              {"scientific_name": "Vitis rotundifolia", "part": "fruit", "category": "edible", "source_name": tb.SRC_NCSU,
               "curator": "hand:x"})
    out, changed = tb.cross_source(t)
    assert list(changed.scientific_name) == ["Acer rubrum"]
    ed = out[(out.scientific_name == "Acer rubrum") & (out.part == "sap")].iloc[0]
    # the cited row keeps what NC State says; the derived column is what the app is given
    assert ed.category == "edible" and ed.category_effective == "conditional"
    assert "another cited source (USDA PLANTS)" in ed.notes
    assert tb.effective(out).tolist() == ["conditional", "toxic", "edible"]
    assert out[out.scientific_name == "Vitis rotundifolia"].category_effective.tolist() == ["edible"]   # no toxic row
    assert wf.norm_trait(ed.to_dict())["category"] == "conditional"
    from transferner.export.bundle import trait_entry
    assert trait_entry(next(out.iloc[[0]].itertuples()))["category"] == "conditional"
    # kept hand rows: the note is dropped before the rule runs again, which reproduces the same rows (no ratchet)
    hand = out[out.scientific_name == "Acer rubrum"].assign(curator="hand:x")
    back = tb._undo_cross_source(hand)
    assert back[back.part == "sap"].category.tolist() == ["edible"] and back[back.part == "sap"].notes.tolist() == [""]
    again, _ = tb.cross_source(back)
    cols = ["category", "category_effective", "notes"]
    assert again.reset_index(drop=True)[cols].equals(hand.reset_index(drop=True)[cols])
    # an older table wrote the change into category: the curator's edible claim is restored
    old = hand.assign(category=["conditional", "toxic"]).drop(columns="category_effective")
    assert tb._undo_cross_source(old).category.tolist() == ["edible", "toxic"]


def test_built_table_keeps_the_cited_category():
    """The cross-source step lives in category_effective only: every row with the cross-source note keeps its
    source's 'edible' and is 'conditional' for the app; every other row has category_effective == category."""
    tr = pd.read_csv(REPO / "data/traits/species_traits.csv", keep_default_na=False)
    assert "category_effective" in tr.columns
    x = tr.notes.str.contains("another cited source (", regex=False)
    assert (tr[x].category == "edible").all() and (tr[x].category_effective == "conditional").all()
    assert (tr[~x].category == tr[~x].category_effective).all()


def test_source_drops_and_missing_usda_input(tmp_path):
    old = _rows({"scientific_name": "Fagopyrum esculentum", "part": "unspecified", "category": "toxic",
                 "source_name": tu.SRC_USDA, "ingestion_toxic": 1},
                {"scientific_name": "Kalmia latifolia", "part": "leaf", "category": "toxic", "source_name": tb.SRC_NCSU})
    assert tb.source_drops(old, old) == []
    drops = tb.source_drops(old, old[old.source_name != tu.SRC_USDA])
    assert len(drops) == 1 and drops[0].startswith("USDA PLANTS: toxic rows 1 -> 0") and "Fagopyrum" in drops[0]
    # a rebuild whose USDA input is missing stops, because the current table has USDA PLANTS rows
    sp, nc = DATA / "manifests/species.parquet", DATA / "raw/ncsu/ncsu_fields.parquet"
    tr = pd.read_csv(REPO / "data/traits/species_traits.csv", keep_default_na=False)
    if not (sp.exists() and nc.exists()) or not (tr.source_name == tu.SRC_USDA).any():
        pytest.skip("needs $TRANSFERNER_DATA and a table with USDA rows")
    for p in (sp, nc):
        d = tmp_path / p.relative_to(DATA)
        d.parent.mkdir(parents=True, exist_ok=True)
        d.symlink_to(p)
    with pytest.raises(SystemExit, match="usda_toxicity.csv is missing"):
        tb.build(root=tmp_path, write=False)


def test_unused_subtaxa_are_listed_as_conflicts():
    infra = pd.DataFrame([
        {"scientific_name": "Sambucus nigra", "subtaxon": "Sambucus nigra ssp. cerulea", "symbol": "SANIC5", "usda_id": 1,
         "values": "Moderate", "species_level_rated": "False", "autonym": "False", "used": "False"},
        {"scientific_name": "Dalea candida", "subtaxon": "Dalea candida var. candida", "symbol": "DACAC", "usda_id": 2,
         "values": "Slight", "species_level_rated": "False", "autonym": "True", "used": "True"}])
    empty = _rows()
    c = tb.conflicts(empty, None, empty, infra)
    c = c[c.kind != "clemson_held"]                    # read from the repo's clemson_curated.csv
    assert c.kind.tolist() == ["usda_subtaxon_not_used"] and c.scientific_name.tolist() == ["Sambucus nigra"]
    assert c.other.tolist() == ["moderate"] and "SANIC5" in c.detail.iloc[0]


def test_clemson_layer_is_well_formed():
    c = pd.read_csv(REPO / tb.CLEMSON_CSV, keep_default_na=False)
    assert set(c.category) <= {"toxic", "edible", "conditional"}
    assert set(c.ingestion_severity) <= {"", "low", "moderate", "high"}
    assert c.source_url.str.match(r"^https://hgic\.clemson\.edu/factsheet/[a-z0-9-]+/$").all()
    assert c.curator.str.startswith("hand:clemson-hgic-").all()
    # facts, not quotes: no quotation marks, and short
    assert not c.fact.str.contains('[“”"]').any() and (c.fact.str.len() <= 120).all()
    tox = c[c.category == "toxic"]
    assert ((tox.contact_toxic == 1) | (tox.ingestion_toxic == 1)).all()
    assert c.status.eq("use").any() and c.status.str.match(r"^(use|held: .+)$").all()
    # held rows never reach the table; used rows do, with the Clemson source and the factsheet link
    tr = pd.read_csv(REPO / "data/traits/species_traits.csv", keep_default_na=False)
    cl = tr[tr.source_name == tb.SRC_CLEMSON]
    used, held = c[c.status == "use"], c[c.status != "use"]
    assert len(cl) == len(used)
    assert not set(zip(held.scientific_name, held.part, held.source_url)) & set(zip(cl.scientific_name, cl.part, cl.source_url))


def test_built_table_never_lowers_nc_state():
    """Every species' severity over all rows is at least NC State's (None never lowers; more toxic wins)."""
    tr = pd.read_csv(REPO / "data/traits/species_traits.csv")
    for c, v in tb.DEFAULTS.items():
        assert c in tr.columns, f"species_traits.csv lacks the D-051 column {c}"
    rank = {"": 9, "low": 1, "moderate": 2, "high": 3}
    sev = lambda d: wf.own([wf.norm_trait(r) for r in d.to_dict("records")])
    for n, g in tr.groupby("scientific_name"):
        nc = g[g.source_name == tb.SRC_NCSU]
        if not (nc.category == "toxic").any():
            continue
        a, b = sev(g), sev(nc)
        assert a.toxic and rank[a.severity] >= rank[b.severity], (n, a.severity, b.severity)


# ----------------------------------------------------------------------------------------- monotone check

def _cat(species):
    return {"species": [{"i": i, "name": n, "common": "", "genus": n.split()[0], "family": f, "traits": t}
                        for i, (n, f, t) in enumerate(species)]}


def test_monotone_check_flags_a_weakened_warning(tmp_path):
    from transferner.export.bundle import assert_monotone, monotone_check
    hi = wf._row("leaf", sev="high")
    old = _cat([("Alpha a", "Rosaceae", [hi]), ("Alpha b", "Rosaceae", [])])
    # Alpha b, a relative of a poisonous species, gains a USDA Slight row of its own: its chip would drop from
    # "Relative of a poisonous species" to "mildly toxic" -> the check must fail
    new = _cat([("Alpha a", "Rosaceae", [hi]), ("Alpha b", "Rosaceae", [wf._usda("low")])])
    res = monotone_check(old, new, tmp_path)
    assert res["same_rules"]["down"] >= 1
    with pytest.raises(SystemExit):
        assert_monotone(res)
    assert (tmp_path / "monotone_same_rules.csv").exists()
    # adding a propagating Severe row to a species without rows only raises warnings
    new2 = _cat([("Alpha a", "Rosaceae", [hi]), ("Alpha b", "Rosaceae", [wf._usda("high")])])
    res2 = monotone_check(old, new2)
    assert res2["same_rules"]["down"] == 0 and res2["as_shipped"]["down"] == 0
    assert_monotone(res2)


def test_carrot_family_rule_never_lowers():
    """Rule (c): a carrot-family genus with only a mild species of its own takes the family's serious level."""
    cat = _cat([("Conium m", "Apiaceae", [wf._row("whole", sev="high")]),
                ("Daucus c", "Apiaceae", [wf._row("leaf", sev="low", contact=1, ing=0), wf._row("root", "edible")])])
    sp = wf.species_from_catalog(cat)
    assert wf.TraitRules(sp, "app072").index.warn_level("Daucus", "Apiaceae") == 1
    new = wf.TraitRules(sp, "d051")
    assert new.index.warn_level("Daucus", "Apiaceae") == 2
    d = new.summaries[1]
    assert d.congener_serious and d.banner_rank == 4          # "relative of a poisonous species" (poison hemlock)


def test_walk_buzz_reads_human_sources_only():
    """User decision 4 (2026-11-30): the walk-mode buzz level is the live level computed from scope '' rows only,
    carrot-family rule included; app 0.7.2 buzzes for its live level-2 genera."""
    cat = _cat([("Quercus a", "Fagaceae", [wf._row("leaf", sev="low"), wf._row("fruit", "edible")]),
                ("Quercus s", "Fagaceae", [wf._usda("moderate")]),                     # post-oak-like: spreads
                ("Gymno d", "Fabaceae", [wf._usda("high")]),                           # USDA only
                ("Conium m", "Apiaceae", [wf._usda("high")]),                          # the family's serious: USDA only
                ("Daucus c", "Apiaceae", [wf._row("leaf", sev="low", contact=1, ing=0)]),
                ("Toxi r", "Anacardiaceae", [wf._row("leaf", sev="high", contact=1, ing=1)])])
    sp = wf.species_from_catalog(cat)
    new, old = wf.TraitRules(sp, "d051"), wf.TraitRules(sp, "app072")
    lv, bz = new.genus_levels(), new.buzz_levels()
    assert lv["Quercus|Fagaceae"] == 2 and bz["Quercus|Fagaceae"] == 1       # the live row warns; no buzz
    assert lv["Gymno|Fabaceae"] == 2 and bz["Gymno|Fabaceae"] == 0
    assert lv["Daucus|Apiaceae"] == 2 and bz["Daucus|Apiaceae"] == 1         # family rule from the human rows too
    assert bz["Conium|Apiaceae"] == 1 and new.index.buzz_level("Zizia", "Apiaceae") == 1
    assert lv["Toxi|Anacardiaceae"] == bz["Toxi|Anacardiaceae"] == 2
    assert old.buzz_levels() == old.genus_levels()                           # 0.7.2 buzzes on its live level


def test_carrot_family_relatives_and_whole_rows():
    """User 2026-11-30, carrot family only and increase-only: (a) a species without rows whose genus relatives are all
    mild also gets the family's (serious first); (b) an own mild 'whole' row no longer hides a more severe row."""
    hem = [wf._row("leaf", sev="high"), wf._row("root", sev="high")]
    cat = _cat([("Conium m", "Apiaceae", hem),
                ("Daucus c", "Apiaceae", [wf._row("leaf", sev="low", contact=1, ing=0)]),
                ("Daucus p", "Apiaceae", []),
                ("Levisticum o", "Apiaceae", [wf._row("whole", sev="low"), wf._row("leaf", "edible")]),
                ("Aethusa c", "Apiaceae", [wf._row("whole", sev="high")]),
                ("Alpha a", "Rosaceae", [wf._row("leaf", sev="low")]), ("Alpha b", "Rosaceae", []),
                ("Beta a", "Rosaceae", hem), ("Beta w", "Rosaceae", [wf._row("whole", sev="low")])])
    sp = wf.species_from_catalog(cat)
    new, old = wf.TraitRules(sp, "d051"), wf.TraitRules(sp, "app072")
    S = {s["name"]: x for s, x in zip(sp, new.summaries)}
    O = {s["name"]: x for s, x in zip(sp, old.summaries)}
    dp = S["Daucus p"]
    assert dp.relative_serious and dp.relative_level == "genus or family"
    # the serious ones first (a stable sort of the genus' mild one, then the family's in its own order)
    assert [x["name"] for x, _ in dp.relatives] == ["Aethusa c", "Conium m", "Daucus c", "Levisticum o"]
    assert not O["Daucus p"].relative_serious                                 # 0.7.2: the genus' mild one only
    assert S["Levisticum o"].congener_serious and S["Levisticum o"].congener["parts"] == ["leaf", "root", "whole"]
    assert O["Levisticum o"].congener is None
    assert S["Aethusa c"].congener is None                                    # a 'whole' row at least as severe covers
    # other families keep 0.7.2's rules: mild genus relatives stay as they are, 'whole' still ends the union
    assert S["Alpha b"].relatives and not S["Alpha b"].relative_serious and S["Alpha b"].relative_level == "genus"
    assert S["Beta w"].congener is None
    for a, b in zip(old.summaries, new.summaries):
        assert b.banner_rank >= a.banner_rank and b.chip_rank >= a.chip_rank


def test_monotone_check_fails_when_a_genus_stops_buzzing(tmp_path):
    """No genus may stop buzzing (user decision 4 extends rule d): a genus whose only serious row becomes a USDA
    rating keeps its live level 2 and its banner, but stops buzzing, and the check must say so."""
    from transferner.export.bundle import assert_monotone, monotone_check
    old = _cat([("Alpha a", "Rosaceae", [wf._row("leaf", sev="high")])])
    new = _cat([("Alpha a", "Rosaceae", [wf._usda("high")])])
    res = monotone_check(old, new, tmp_path)
    for name in ("same_rules", "as_shipped"):
        assert res[name]["by_kind"].get(("buzz", "DOWN")) == 1 and res[name]["down"] == 1, res[name]["by_kind"]
        assert res[name]["buzz_old"] == 1 and res[name]["buzz_new"] == 0
    assert res["old_app"]["down"] == 0                                        # 0.7.2 buzzes on the live level
    with pytest.raises(SystemExit):
        assert_monotone(res)
    assert "buzz" in set(pd.read_csv(tmp_path / "monotone_as_shipped.csv").kind)


def test_monotone_check_passes_a_rebuild_of_a_usda_catalog():
    """Once a bundle with D-051 rows is published, a bundle rebuilt from the same table must pass every enforced
    comparison. as_shipped reads such a baseline with the D-051 rules: 0.7.2's rules would count the USDA rows that
    D-051 keeps off relatives and off the buzz on purpose, and fail on decreases no data can clear (review, D-051)."""
    from transferner.export.bundle import assert_monotone, catalog_predates_d051, monotone_check, monotone_enforced
    cat = _cat([("Quercus a", "Fagaceae", [wf._row("leaf", sev="low"), wf._row("fruit", "edible")]),
                ("Quercus s", "Fagaceae", [wf._usda("moderate")]),                     # spreads: live 2, no buzz
                ("Gymno d", "Fabaceae", [wf._usda("high")]), ("Gymno r", "Fabaceae", []),
                ("Gamma sli", "Fabaceae", [wf._usda("low")]), ("Gamma rel", "Fabaceae", []),   # flags itself only
                ("Delta cult", "Rosaceae", [wf._usda("high", "cultivar", "Bradford")]), ("Delta rel", "Rosaceae", [])])
    sp = wf.species_from_catalog(cat)
    old, new = wf.TraitRules(sp, "app072"), wf.TraitRules(sp, "d051")
    # the case the old design failed: 0.7.2 buzzes for oaks and Gymno on this catalog, the D-051 rules do not
    assert old.buzz_levels()["Quercus|Fagaceae"] == 2 and new.buzz_levels()["Quercus|Fagaceae"] < 2
    assert any(a.banner_rank > b.banner_rank for a, b in zip(old.summaries, new.summaries))
    assert not catalog_predates_d051(sp)
    res = monotone_check(cat, cat)
    assert res["as_shipped"]["old_rules"] == "d051" and res["same_rules"]["old_rules"] == "d051"
    for name in ("same_rules", "as_shipped", "old_app"):
        assert res[name]["down"] == 0 and res[name]["up"] == 0, (name, res[name]["by_kind"])
    assert_monotone(res, monotone_enforced(0))
    # a pre-D-051 baseline (no scope, level, cultivar or propagate) is still read with 0.7.2's rules
    pre = _cat([("Alpha a", "Rosaceae", [wf._row("leaf", sev="high")])])
    assert catalog_predates_d051(wf.species_from_catalog(pre))
    assert monotone_check(pre, pre)["as_shipped"]["old_rules"] == "app072"
    # and a D-051-era baseline still catches a real loss: the rebuilt table drops Gymno d's Severe row
    lost = _cat([(n, f, [] if n == "Gymno d" else t) for n, f, t in
                 [(s["name"], s["family"], s["traits"]) for s in cat["species"]]])
    res2 = monotone_check(cat, lost)
    assert res2["as_shipped"]["down"] >= 1 and res2["same_rules"]["down"] >= 1
    with pytest.raises(SystemExit):
        assert_monotone(res2, monotone_enforced(0))


def test_monotone_baseline_is_the_published_bundle(tmp_path):
    """The gate compares against the catalog latest.json names (what phones hold), never a fixed version, and
    enforces old_app when the bundle's min_app lets app 0.7.2 install it."""
    from transferner.export.bundle import (D051_APP_VERSION_CODE, monotone_baselines, monotone_enforced,
                                           published_catalog)
    assert published_catalog(tmp_path) is None and monotone_baselines(tmp_path, "published") == []
    (tmp_path / "bundle/0.9").mkdir(parents=True)
    (tmp_path / "bundle/latest.json").write_text(json.dumps({"version": "0.9", "manifest": "0.9/manifest.json"}))
    with pytest.raises(SystemExit):
        published_catalog(tmp_path)                    # latest.json names a version without a catalog
    (tmp_path / "bundle/0.9/catalog.json").write_text("{}")
    assert published_catalog(tmp_path) == tmp_path / "bundle/0.9/catalog.json"
    assert monotone_baselines(tmp_path, "published,bundle/0.8/catalog.json") == [
        tmp_path / "bundle/0.9/catalog.json", tmp_path / "bundle/0.8/catalog.json"]
    assert monotone_baselines(tmp_path, "") == []
    assert "old_app" in monotone_enforced(0) and "old_app" in monotone_enforced(D051_APP_VERSION_CODE - 1)
    assert monotone_enforced(D051_APP_VERSION_CODE) == ("same_rules", "as_shipped")


@pytest.mark.skipif(not (DATA / "bundle/latest.json").exists() or not (DATA / "manifests/species.parquet").exists(),
                    reason="needs $TRANSFERNER_DATA (a published bundle, species.parquet)")
def test_new_table_is_monotone_against_the_published_bundle():
    from transferner.export.bundle import (assert_monotone, catalog_species, monotone_check, monotone_enforced,
                                           published_catalog)
    old = json.loads(published_catalog(DATA).read_text())
    res = monotone_check(old, {"species": catalog_species(DATA, REPO)})
    assert_monotone(res, monotone_enforced(0))         # also for phones still on app 0.7.2


def test_truth_scopes_human_first_and_once():
    cat = _cat([("Alpha a", "Rosaceae", [wf._row("leaf", sev="high")]), ("Beta b", "Fabaceae", [wf._usda("high")])])
    sp = wf.species_from_catalog(cat)
    t = wf.truth_sets(sp, "human,all")
    assert list(t) == ["human", "all"]
    assert t["human"]["toxic"].tolist() == [True, False] and t["all"]["toxic"].tolist() == [True, True]
    nc_only = wf.species_from_catalog(_cat([("Alpha a", "Rosaceae", [wf._row("leaf", sev="high")])]))
    assert list(wf.truth_sets(nc_only, "human,all")) == ["human"]   # identical truths are reported once


# ----------------------------------------------------------------------------------------- parity fixture

def test_parity_fixture_is_current_and_deterministic():
    p = REPO / "tests/fixtures/warning_parity.json"
    f = wf.parity_fixture()
    assert f == wf.parity_fixture()
    assert json.loads(p.read_text()) == json.loads(json.dumps(f)), \
        "tests/fixtures/warning_parity.json is stale: python -m transferner.eval.warning_flags --write-parity " \
        "tests/fixtures/warning_parity.json"
    sp = f["catalog"]["species"]
    assert len(sp) >= 30
    ex = {s["name"]: e for s, e in zip(sp, f["expect"]["species"])}
    assert set(ex["Alpha nca"]) == {"i", "toxic", "serious", "severity", "relative", "relative_serious", "relative_level",
                                    "congener", "congener_serious", "congener_severity", "congener_parts", "needs_caution"}
    lv = f["expect"]["genus_level"]
    assert all(set(v) == {"level", "buzz_level"} for v in lv.values())
    assert {f"{s['genus']}|{s['family']}" for s in sp} <= set(lv)
    # the cases the spec lists
    assert ex["Beta sev"]["serious"] and ex["Beta rel"]["relative_serious"]               # USDA-only Severe spreads
    assert ex["Gamma sli"]["toxic"] and not ex["Gamma rel"]["relative"]                  # Slight flags itself only
    assert not ex["Gamma edi"]["congener"]
    assert ex["Delta cult"]["serious"] and not ex["Delta rel"]["needs_caution"]          # cultivar-only stays put
    assert lv["Delta|Rosaceae"]["level"] == 0 and lv["Gamma|Fabaceae"]["level"] == 0
    assert not ex["Zeta none"]["needs_caution"]                                          # USDA None: no row
    assert ex["Epsilon raise"]["severity"] == "high"                                     # USDA raises NC low
    assert ex["Daucus car"]["congener_serious"] and lv["Daucus|Apiaceae"] == {"level": 2, "buzz_level": 2}
    assert ex["Osmo cla"]["congener_serious"] and ex["Zizia aur"]["relative_serious"]
    # user 2026-11-30: a carrot-family species whose genus relatives are all mild also gets the family's (hemlocks)
    assert ex["Daucus pus"]["relative_serious"] and ex["Daucus pus"]["relative_level"] == "genus or family"
    assert ex["Zizia aur"]["relative_level"] == "family"
    # ... and an own mild "whole" row no longer hides the hemlocks (lovage); a named part still covers that part
    assert ex["Levis off"]["congener_serious"] and ex["Levis off"]["congener_parts"] == ["root", "whole"]
    assert ex["Sium sua"]["congener_parts"] == ["leaf", "whole"]                         # Cicuta's root: covered
    assert not ex["Alpha whole"]["congener"]                                             # other families: 0.7.2's rule
    # user decision 4: USDA ratings raise the live level, never the walk-mode buzz level
    assert lv["Beta|Fabaceae"] == {"level": 2, "buzz_level": 0}
    assert lv["Nu|Fagaceae"] == {"level": 2, "buzz_level": 1} and lv["Mu|Ericaceae"] == {"level": 2, "buzz_level": 1}
    assert lv["Ptilimnium|Apiaceae"] == {"level": 2, "buzz_level": 2}                    # a detector-only genus
    assert ex["Theta unst"]["serious"] and ex["Theta unst"]["severity"] == ""            # unstated stays serious
    assert ex["Eta cond"]["toxic"] and not ex["Eta cond"]["serious"]
    rows = [t for s in sp for t in s["traits"]]
    assert all({"scope", "level", "cultivar", "propagate"} <= set(t) for t in rows)
