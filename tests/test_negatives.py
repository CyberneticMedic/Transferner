"""negatives.py v2 (2026-11-30: more Open Images plant_free frames), on synthetic inputs (CPU, no data, no network):
  - the id-hash split and the D-044 Open Images URL are what they were; fetch sends the generic User-Agent, picks the
    bucket folder by OI split, and skips files already on disk;
  - plant-related classes: the boxable Plant/Fruit/Vegetable subtrees, names, taxa, genera, co-occurrence, and the
    reviewed exceptions;
  - selection end to end on a tiny Open Images tree (CRLF label files like the real ones): verified / screened /
    machine tiers, and every exclusion (plant positive, plant box, plant machine label, already used, not on the bucket);
  - strata, water-filled quotas, tier priority and the person cap;
  - the INT8 audit reduction and the v2 manifest: every old row unchanged, firing frames hard or dropped by the rule."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from transferner.data import negatives as N


def test_split_of_is_the_d044_hash():
    for key in ("oi000002b66c9c498e", "coco42", "plxyz.jpg"):
        h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 10
        assert N.split_of(key) == ("test" if h == 0 else "val" if h == 1 else "train")
    ids = [f"{i:016x}" for i in range(3000)]
    share = pd.Series([N.split_of("oi" + i) for i in ids]).value_counts(normalize=True)
    assert abs(share["train"] - 0.8) < 0.03 and abs(share["val"] - 0.1) < 0.03


def test_oi_url_defaults_to_train_for_d044_rows():
    old = SimpleNamespace(image_id="abc")                              # openimages_select rows have no oi_split
    assert N.oi_url(old) == "https://open-images-dataset.s3.amazonaws.com/train/abc.jpg"
    assert N.oi_url(SimpleNamespace(image_id="abc", oi_split="validation")).endswith("/validation/abc.jpg")
    assert N.oi_url(SimpleNamespace(image_id="abc", oi_split=None)).endswith("/train/abc.jpg")


def test_fetch_user_agent_split_and_resume(tmp_path, monkeypatch):
    import urllib.request
    seen = []

    class Resp:
        def __init__(self, url):
            self.url = url

        def read(self):
            return b"jpeg:" + self.url.encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen.append((req.full_url, req.get_header("User-agent")))
        return Resp(req.full_url)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    (tmp_path / "d").mkdir()
    (tmp_path / "d/have.jpg").write_bytes(b"x")
    df = pd.DataFrame({"path": ["d/a.jpg", "d/b.jpg", "d/have.jpg"], "image_id": ["a", "b", "have"],
                       "oi_split": ["train", "test", "train"]})
    assert N.fetch(tmp_path, df, workers=2) == 3
    assert sorted(seen) == [("https://open-images-dataset.s3.amazonaws.com/test/b.jpg", "transferner-research/0.1"),
                            ("https://open-images-dataset.s3.amazonaws.com/train/a.jpg", "transferner-research/0.1")]
    assert (tmp_path / "d/b.jpg").read_bytes().endswith(b"/test/b.jpg")
    assert (tmp_path / "d/have.jpg").read_bytes() == b"x" and not list(tmp_path.glob("d/*.part"))


HIER = {"LabelName": "/m/root", "Subcategory": [
    {"LabelName": "/m/plant", "Subcategory": [{"LabelName": "/m/tree", "Subcategory": [{"LabelName": "/m/palm"}]},
                                              {"LabelName": "/m/flower"}]},
    {"LabelName": "/m/food", "Subcategory": [{"LabelName": "/m/fruit", "Subcategory": [{"LabelName": "/m/apple"}]},
                                             {"LabelName": "/m/pizza"}, {"LabelName": "/m/mushroom"}]},
    {"LabelName": "/m/car"}, {"LabelName": "/m/pot"}]}
BOXNAMES = {"/m/plant": "Plant", "/m/tree": "Tree", "/m/palm": "Palm tree", "/m/flower": "Flower", "/m/food": "Food",
            "/m/fruit": "Fruit", "/m/apple": "Apple", "/m/pizza": "Pizza", "/m/mushroom": "Mushroom", "/m/car": "Car",
            "/m/pot": "Flowerpot"}


def test_box_plant_classes_takes_the_subtrees_and_extras():
    got = N.box_plant_classes(HIER, BOXNAMES)
    assert set(got.values()) == {"Plant", "Tree", "Palm tree", "Flower", "Fruit", "Apple", "Mushroom", "Flowerpot"}


def test_word_plant_classes():
    names = pd.Series(["Tree", "Car", "Rosa canina", "Rosa", "Rosacea Lane", "Baseball cap", "Soccer", "Asterales",
                       "Rosaceae", "Thuya", "Orange (Color)", "Orange (fruit)", "Kitchen", "Black-eyed susan",
                       "Window blind", "Street light", "Sky", "Snow", "Hiking", "Butterfly", "Garnish", "Crop top"])
    why = dict(zip(names, N.word_plant_classes(names, genera={"Rosa"}, common={"black-eyed susan"})))
    assert why["Tree"] == why["Orange (fruit)"] == why["Soccer"] == why["Hiking"] == why["Butterfly"] == "word"
    assert why["Rosa canina"] == why["Rosa"] == "genus" and why["Rosacea Lane"] == ""
    assert why["Asterales"] == why["Rosaceae"] == "taxon"
    assert why["Thuya"] == "extra" and why["Black-eyed susan"] == "common" and why["Garnish"] == "word"
    for n in ("Car", "Baseball cap", "Orange (Color)", "Kitchen", "Window blind", "Street light", "Sky", "Snow", "Crop top"):
        assert why[n] == "", n


def test_cooccurrence_and_thresholds():
    # 4 photos; class 0 = Plant (core), 1 = Fruit (produce), 2 = Meadow-like, 3 = Car, 4 = Banana-like
    img = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
    lab = np.array([0, 2, 0, 2, 3, 2, 3, 1, 4])
    pos = np.ones(9, bool)
    pos[5] = False                                                     # photo 2: class 2 verified ABSENT
    co = N.cooccurrence(img, lab, pos, 5, core=np.array([0]), produce=np.array([1]))
    assert co.n.tolist() == [2, 1, 2, 2, 1]
    assert co.p_core[2] == 1.0 and co.p_core[3] == 0.0 and co.p_produce[4] == 1.0 and co.p_produce[3] == 0.5
    cls = pd.DataFrame({"LabelName": ["/m/plant", "/m/fruit", "/m/meadowish", "/m/car", "/m/bananaish"],
                        "DisplayName": ["Plant", "Fruit", "Grassy knoll", "Car", "Yellow thing"]})
    hier = {"LabelName": "/m/root", "Subcategory": [{"LabelName": "/m/plant"}, {"LabelName": "/m/car"}]}
    pl = N.oi_plant_classes(cls, hier, co, min_n=1)
    assert dict(zip(pl.DisplayName, pl.why)) == {"Plant": "box", "Fruit": "word", "Grassy knoll": "word",
                                                 "Yellow thing": "cooc_produce"}
    cls2 = cls.assign(DisplayName=["Plant", "Fruit", "Knoll", "Car", "Yellow thing"])
    pl2 = N.oi_plant_classes(cls2, hier, co, min_n=1)
    assert dict(zip(pl2.DisplayName, pl2.why))["Knoll"] == "cooc_plant"
    assert "Yellow thing" not in set(N.oi_plant_classes(cls2, hier, co, min_n=2).DisplayName)   # too few photos


def test_assign_strata_rarest_hit():
    strata = {"a": ("Car", "Bus"), "b": ("Car", "Sky"), "c": ("Snow",)}
    labels = pd.Series([["Car"], ["Bus", "Snow"], ["Bus"], ["Sky"], ["Dog"], ["Car", "Sky"]])
    # hits: a 4 photos (0,1,2,5), b 3 (0,3,5), c 1 (1)
    assert N.assign_strata(labels, strata).tolist() == ["b", "c", "a", "b", "other", "b"]
    tie = pd.Series([["Car"], ["Car"]])                                # equal counts: the first name wins
    assert N.assign_strata(tie, {"z": ("Car",), "y": ("Car",)}).tolist() == ["y", "y"]


def test_quotas_water_filling():
    q = N.quotas({"a": 10, "b": 100, "c": 1000}, 300)
    assert q == {"a": 10, "b": 100, "c": 190}
    q = N.quotas({"a": 10, "b": 100, "c": 1000}, 300, {"c": 50})
    assert q == {"a": 10, "b": 100, "c": 50}
    q = N.quotas({s: 1000 for s in "abc"}, 100)
    assert sum(q.values()) == 100 and max(q.values()) - min(q.values()) <= 1


def test_stratified_pick_tier_priority_person_cap_and_seed():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"image_id": [f"{i:016x}" for i in range(n)],
                       "stratum": rng.choice(["water", "people", "art_text"], n, p=[0.6, 0.25, 0.15]),
                       "tier": rng.choice(["verified", "screened", "machine"], n, p=[0.1, 0.2, 0.7])})
    df["human"] = [["Person", "Water"] if rng.random() < 0.7 else ["Water"] for _ in range(n)]
    s = N.stratified_pick(df, 900, seed=3, cap_share={"art_text": 0.02})
    assert len(s) == 900 and s.image_id.is_unique
    c = s.stratum.value_counts()
    assert c["art_text"] == 18 and abs(c["water"] - c["people"]) <= 1
    pers = s.groupby("stratum").human.apply(lambda h: np.mean(["Person" in x for x in h]))
    assert pers["water"] <= N.PERSON_CAP + 1e-9 and pers["people"] > 0.6     # no cap where people are the subject
    w = s[s.stratum == "water"]
    pool_v = df[(df.stratum == "water") & (df.tier == "verified") & ~df.human.map(lambda h: "Person" in h)]
    assert set(pool_v.image_id) <= set(w.image_id)                    # every verified non-person water photo first
    s2 = N.stratified_pick(df, 900, seed=3, cap_share={"art_text": 0.02})
    assert s.image_id.tolist() == s2.image_id.tolist()


def _csv(path: Path, df: pd.DataFrame, crlf: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = df.to_csv(index=False, lineterminator="\n")
    if crlf:                                                           # the real label files: LF header, CRLF rows
        head, rest = text.split("\n", 1)
        text = head + "\n" + rest.replace("\n", "\r\n")
    path.write_text(text)


def _tiny_open_images(root: Path) -> None:
    oi, op = root / N.OI, root / "raw/openimages_plants"
    names = {"/m/05s2s": "Plant", "/m/07j7r": "Tree", "/m/0c9ph5": "Flower", "/m/02xwb": "Fruit", "/m/0f4s2w": "Vegetable",
             "/m/0k4j": "Car", "/m/01g317": "Person", "/m/04yx4": "Man", "/m/0cgh4": "Building", "/m/07yv9": "Vehicle",
             "/m/03fp41": "Houseplant", "/m/0jbk": "Animal", "/m/0bt9lr": "Dog", "/m/06m_p": "Snow", "/m/01bqvp": "Sky",
             "/m/0hiking": "Hiking", "/m/0fm3zh": "Flowerpot"}
    _csv(oi / "oidv7-class-descriptions.csv", pd.DataFrame({"LabelName": list(names), "DisplayName": list(names.values())}))
    (oi / "bbox_labels_600_hierarchy.json").write_text(json.dumps({"LabelName": "/m/0bl9f", "Subcategory": [
        {"LabelName": "/m/05s2s", "Subcategory": [{"LabelName": "/m/07j7r"}, {"LabelName": "/m/0c9ph5"},
                                                 {"LabelName": "/m/03fp41"}]},
        {"LabelName": "/m/0k4j"}, {"LabelName": "/m/01g317"}, {"LabelName": "/m/0bt9lr"}]}))
    P, T, F, C, PE, B, H, D, S = "/m/05s2s", "/m/07j7r", "/m/0c9ph5", "/m/0k4j", "/m/01g317", "/m/0cgh4", "/m/0hiking", "/m/0bt9lr", "/m/06m_p"
    rows = [  # (image, label, confidence)
        ("a000000000000001", P, 0), ("a000000000000001", C, 1),                 # verified, kept
        ("a000000000000002", P, 0), ("a000000000000002", T, 1),                 # Tree verified present: out
        ("a000000000000003", P, 0), ("a000000000000003", D, 1),                 # verified, but a machine Tree: out
        ("a000000000000004", T, 0), ("a000000000000004", B, 1),                 # screened, kept
        ("a000000000000005", B, 1), ("a000000000000005", PE, 1),                # machine tier, kept
        ("a000000000000006", P, 0), ("a000000000000006", H, 1),                 # Hiking (a vegetated-scene word): out
        ("a000000000000007", P, 0), ("a000000000000007", S, 1),                 # already in negatives.parquet: out
        ("a000000000000008", F, 0), ("a000000000000008", C, 1),                 # plant box (Flowerpot): out
        ("b000000000000001", P, 0), ("b000000000000001", C, 1),                 # not on the bucket: out
        ("a000000000000009", P, 1), ("a000000000000009", C, 1),                 # plant: out
    ]
    lab = pd.DataFrame(rows, columns=["ImageID", "LabelName", "Confidence"]).assign(Source="verification")
    lab = lab[["ImageID", "Source", "LabelName", "Confidence"]].assign(Confidence=lambda d: d.Confidence.astype(float))
    _csv(oi / "oidv7-train-annotations-human-imagelabels.csv", lab[lab.ImageID != "a000000000000004"], crlf=True)
    _csv(op / "validation-annotations-human-imagelabels.csv", lab[lab.ImageID == "a000000000000004"], crlf=True)
    _csv(oi / "oidv7-test-annotations-human-imagelabels.csv", lab.iloc[:0])
    mach = pd.DataFrame({"ImageID": ["a000000000000003", "a000000000000001", "a000000000000005"], "Source": "machine",
                         "LabelName": [T, C, B], "Confidence": [0.61, 0.9, 0.8]})
    _csv(oi / "oidv7-train-annotations-machine-imagelabels.csv", mach)
    _csv(oi / "oidv7-val-annotations-machine-imagelabels.csv", mach.iloc[:0])
    _csv(oi / "oidv7-test-annotations-machine-imagelabels.csv", mach.iloc[:0])
    box_cols = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated",
                "IsGroupOf", "IsDepiction", "IsInside"]
    box = pd.DataFrame([["a000000000000008", "xclick", "/m/0fm3zh", 1, 0.1, 0.2, 0.1, 0.2, 0, 0, 0, 1, 0],
                        ["a000000000000001", "xclick", C, 1, 0.1, 0.5, 0.1, 0.5, 0, 0, 0, 0, 0]], columns=box_cols)
    _csv(op / "train-annotations-bbox.csv", box)
    _csv(op / "validation-annotations-bbox.csv", box.iloc[:0])
    _csv(oi / "test-annotations-bbox.csv", box.iloc[:0])
    meta_cols = ["ImageID", "Subset", "OriginalURL", "OriginalLandingURL", "License", "AuthorProfileURL", "Author", "Title",
                 "OriginalSize", "OriginalMD5", "Thumbnail300KURL", "Rotation"]
    def meta(ids, subset):
        return pd.DataFrame([[i, subset, "u", f"https://flickr/{i}", "https://creativecommons.org/licenses/by/2.0/", "p",
                              f"author, \"{i[-1]}\"", "a title, with comma", 1, "m", "t", 0] for i in ids], columns=meta_cols)
    train_ids = [f"a00000000000000{k}" for k in (1, 2, 3, 5, 6, 7, 8, 9)]
    _csv(oi / "train-images-boxable-with-rotation.csv", meta(train_ids, "train"))
    _csv(op / "validation-images-with-rotation.csv", meta(["a000000000000004"], "validation"))
    _csv(oi / "test-images-with-rotation.csv", meta([], "test"))
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"genus": ["Rosa"], "common_name": ["dog rose"]}).to_parquet(root / "manifests/species.parquet")
    pd.DataFrame({"path": ["raw/negatives/openimages/plant_free/a000000000000007.jpg"], "source": "openimages",
                  "kind": "plant_free", "image_id": ["a000000000000007"]}).to_parquet(root / "manifests/negatives.parquet")


def test_v2_select_end_to_end(tmp_path):
    _tiny_open_images(tmp_path)
    sel = N.v2_select(tmp_path, 100, log=lambda *a: None)
    got = dict(zip(sel.image_id, sel.tier))
    assert got == {"a000000000000001": "verified", "a000000000000004": "screened", "a000000000000005": "machine"}
    r = sel.set_index("image_id")
    assert r.loc["a000000000000004", "oi_split"] == "validation" and r.loc["a000000000000001", "oi_split"] == "train"
    assert r.loc["a000000000000001", "path"] == f"{N.V2_DIR}/a000000000000001.jpg"
    assert r.loc["a000000000000001", "split"] == N.split_of("oia000000000000001")
    assert r.loc["a000000000000001", "author"] == 'author, "1"' and r.loc["a000000000000001", "url"] == "https://flickr/a000000000000001"
    assert r.loc["a000000000000001", "oi_labels"] == "Car" and r.loc["a000000000000001", "category"] == "vehicle"
    assert (sel.kind == "plant_free").all() and (sel.source == "openimages").all()
    pc = pd.read_csv(tmp_path / N.V2_OPS / "plant_classes.csv")
    assert {"Plant", "Tree", "Flower", "Houseplant", "Hiking", "Flowerpot"} <= set(pc.DisplayName)
    assert not {"Car", "Person", "Snow", "Sky", "Dog"} & set(pc.DisplayName)
    assert (tmp_path / N.V2_OPS / "selection.parquet").exists()
    assert list(pd.read_parquet(tmp_path / "manifests/negatives.parquet").image_id) == ["a000000000000007"]   # untouched


def test_per_photo_reduction():
    z = dict(img=np.array([0, 0, 2]), score=np.array([0.3, 0.7, 0.4], np.float32),
             box=np.array([[0, 0, 10, 10], [10, 20, 30, 40], [0, 0, 448, 448]], np.float32),
             presence=np.array([0.1, 0.9, 0.2], np.float32))
    r = N.per_photo(z, 3, 448, presence_thr=0.5233)
    assert r.box_max.tolist() == [0.7, -1.0, 0.4] and r.n_fire_boxes.tolist() == [1, 0, 0]
    assert r.fire.tolist() == [True, True, False]
    assert np.allclose(r.loc[0, ["x0", "y0", "x1", "y1"]].astype(float), np.array([10, 20, 30, 40]) / 448)
    assert np.isnan(r.loc[1, "x0"])


def test_v2_manifest_keeps_old_rows_and_applies_rule():
    old = pd.DataFrame({"path": ["c/1.jpg", "o/2.jpg"], "source": ["coco", "openimages"], "kind": ["plant_free", "plant_vg"],
                        "veg_frac": [0.0, np.nan], "license": ["coco:1", "cc"], "split": ["train", "val"],
                        "category": [None, None], "image_id": [None, "2"], "author": [None, "x"], "url": [None, "u"]})
    sel = pd.DataFrame({"path": [f"v/{i}.jpg" for i in range(5)], "source": "openimages", "kind": "plant_free",
                        "veg_frac": np.nan, "license": "cc", "split": ["train"] * 4 + ["test"], "category": "water",
                        "image_id": [str(i) for i in range(5)], "author": "a", "url": "u", "tier": "machine",
                        "oi_split": "train", "oi_labels": "Water", "oi_machine": ""})
    aud = pd.DataFrame({"path": [f"v/{i}.jpg" for i in range(4)], "presence": [0.9, 0.1, 0.1, 0.6],
                        "box_max": [0.2, 0.8, 0.1, 0.55], "n_fire_boxes": [0, 1, 0, 1]})
    on_disk = np.array([True, True, True, True, False])
    keep = N.v2_manifest(old, sel, aud, on_disk, {"keep_firing": True}, 0.5233)
    assert keep.iloc[:2][list(old.columns)].equals(old)
    assert (keep.iloc[:2].tier == "d044").all() and not keep.iloc[:2].hard.any()
    new = keep.iloc[2:].set_index("image_id")
    assert list(new.index) == ["0", "1", "2", "3"]                     # 4 not on disk
    assert new.hard.tolist() == [True, True, False, True] and (new.kind == "plant_free").all()
    cut = N.v2_manifest(old, sel, aud, on_disk, {"keep_firing": False, "cut_presence": 0.8, "cut_box": 0.7}, 0.5233)
    c = cut.iloc[2:].set_index("image_id")
    assert c.kind.tolist() == ["plant_suspect", "plant_suspect", "plant_free", "plant_free"]
    assert c.hard.tolist() == [False, False, False, True]
    assert cut.hard.dtype == bool and cut.iloc[:2][list(old.columns)].equals(old)
    owl = pd.DataFrame({"path": ["v/2.jpg", "v/3.jpg", "o/2.jpg"], "owl_max": [0.45, 0.05, 0.9]})
    ow = N.v2_manifest(old, sel, aud, on_disk, {"keep_firing": False, "cut_presence": 0.8, "cut_box": 0.7, "owl_cut": 0.3},
                       0.5233, owl)
    assert ow.iloc[2:].kind.tolist() == ["plant_suspect", "plant_suspect", "plant_suspect", "plant_free"]
    assert ow.iloc[:2].kind.tolist() == ["plant_free", "plant_vg"] and ow.iloc[1].owl_max == 0.9   # old kinds kept
    assert ow.iloc[:2][list(old.columns)].equals(old) and np.isnan(ow.iloc[2].owl_max)
    nocut = N.v2_manifest(old, sel, aud, on_disk, {"keep_firing": True}, 0.5233, owl)
    assert (nocut.iloc[2:].kind == "plant_free").all() and nocut.iloc[4].owl_max == 0.45


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
