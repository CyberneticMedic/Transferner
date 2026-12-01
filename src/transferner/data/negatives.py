"""Background and true-negative imagery for the live detector (user request 2026-11-24; D-044).

Two kinds of frames, from three sources downloaded by scripts/fetch_negatives.sh:
  plant_free   frames with no plant at all, to teach objectness and the whole-frame head "no plant here" and to
               calibrate the plant-presence gate:
                 COCO 2017      no stuff pixels of tree/grass/bush/plant-other/flower/leaves/moss/straw/branch, nor of
                                playingfield/hill/mountain (usually turf or vegetated slopes), no potted plant, and no
                                plant food (stuff fruit/vegetable/salad; things banana, apple, orange, broccoli, carrot)
                 Open Images    human-verified "Plant" absent, and no vegetation label verified present
  vegetation   scenes dominated by unlabelled vegetation (forest, field, meadow): canvases for seam-free
               copy-paste composites (audit segmentation_localization-01), and "plants, but not one subject":
                 COCO 2017      plant stuff >= 50% of the pixels
                 Places365      val_large photos of natural vegetated categories (forest, field, meadow, ...)
                 Open Images    verified Forest / Woodland / Grassland / Meadow / Jungle / Vegetation present
Splits are by a hash of the image id (80/10/10), so negatives never cross train/val/test.
D-046 Visual Genome audit (--vg): COCO-Stuff misses small and distant plants. Visual Genome (CC BY 4.0) has free-text
object boxes on 51K of the COCO frames; a plant_free COCO frame with a VG tree, bush, flower, grass, leaf, hedge,
vine, ... object (prints, patterns and shadows excluded) becomes kind "plant_vg", which no consumer reads. A full
rebuild re-applies it when raw/visual_genome/json/ is present.
Writes $TRANSFERNER_DATA/manifests/negatives.parquet; with --fetch-openimages N also downloads N Open Images
photos per kind (resumable, 16 at a time, from the public S3 bucket) into raw/negatives/openimages/<kind>/.
  python -m transferner.data.negatives [--fetch-openimages 30000]
  python -m transferner.data.negatives --vg        # only the VG audit, applied to the existing manifest

v2: about 250,000 more varied Open Images plant_free frames (user, 2026-11-30: "ensure true negatives account for at
least 10% of the total dataset"). Writes NEW files only; manifests/negatives.parquet and everything the queued runs
read stay untouched. manifests/negatives_v2.parquet is every negatives.parquet row unchanged, plus the new frames.
  Sources on the public S3 bucket only (boxable train, validation and test; the other 5.6M train photos are not
  there): human-verified labels (oidv7-*-annotations-human-imagelabels.csv), boxes, and machine labels
  (oidv7-*-annotations-machine-imagelabels.csv, a Google classifier's labels at confidence >= 0.5).
  Plant-related classes (`oi_plant_classes`; the full list with the reason per class goes to ops/negv2/plant_classes.csv):
    boxable  the Plant, Fruit and Vegetable subtrees of bbox_labels_600_hierarchy.json: Plant, Houseplant, Tree,
             Christmas tree, Palm tree, Maple, Willow, Flower, Lavender (Plant), Rose, Common sunflower, Lily; Fruit,
             Apple, Grape, Common fig, Pear, Strawberry, Tomato, Lemon (plant), Banana, Orange (fruit), Peach, Mango,
             Pineapple, Grapefruit, Pomegranate, Watermelon, Cantaloupe; Vegetable, Cucumber, Radish, Artichoke,
             Potato, Garden Asparagus, Squash (Plant), Pumpkin, Zucchini, Cabbage, Carrot, Salad, Broccoli, Bell pepper,
             Winter melon; plus Flowerpot, Coconut and Mushroom (forest-floor fungi sit in moss and litter)
    named    any image-level class whose name has a plant, vegetation, produce, vegetated-scene or turf-sport word
             (PLANT_WORDS: tree, flower, leaf, grass, shrub, garden, forest, park, lawn, field, meadow, fruit,
             vegetable, berry, herb, the common crop, fruit, flower and tree names, soccer, golf, ...), a botanical
             order or family suffix (-ales, -aceae), or a genus or common name of manifests/species.parquet
    co-occurring  any class verified present on >= 100 train photos of which >= 70% also carry a verified core
             plant class (CORE_PLANT: Plant, Tree, Flower, Grass, Leaf, Lawn, Forest, Garden, Vegetation, ...), or
             >= 60% a verified produce class (Fruit, Vegetable, Berry, ...): plant taxa and vegetated scenes
             (Meadow, Botanical garden, Hedge, Trail, Rural area, Pasture, Hill, Soil, Bee, ...)
  Tiers (column `tier`; both kind plant_free):
    verified   "Plant" human-verified ABSENT (as above), and no plant-related class verified present, boxed
               (IsDepiction included) or machine-labelled
    screened   "Plant" not verified either way, but a core plant class (Tree, Flower, Houseplant, ...) verified absent,
               and no plant-related class verified present, boxed or machine-labelled
    machine    no plant-related label verified either way, none boxed (boxes exist for every verified-present class)
               and none machine-labelled. Needed for volume: the bucket holds only ~31K new verified and ~27K
               screened frames (2026-11-30), against ~250K wanted. The detector audit below checks every frame.
  Variety: each photo goes to the rarest of the scene/object strata (STRATA) its labels hit; quotas are water-filled
  so no stratum exceeds an equal share, drawings/text/screens are capped at 3%, verified photos first in each stratum,
  and outside the people/event/clothing strata at most 30% of a stratum carries a verified "Person".
  Audit (export venv, CPU): the shipped INT8 detector (bundle detector_rg.tflite) scores every new frame; a frame
  "fires" at presence >= presence_boxes (tuning.json) or a box >= 0.5. ops/negv2/rule.json, fixed after looking at
  contact sheets, says whether firing frames stay (hard=True, the valuable hard negatives) or which are dropped (kind
  "plant_suspect", which no consumer reads). The INT8 detector misses background vegetation (of 50 non-firing frames,
  6 show grass, shrubs, ivy or a vegetated slope), so an OWLv2 plant screen (--v2-owl, GPU, queued) adds owl_max, and
  rule.json's owl_cut, once fixed by eye, drops the frames it flags.
  python -m transferner.data.negatives --v2-select 250000      # ops/negv2/selection.parquet + plant_classes.csv
  python -m transferner.data.negatives --v2-more 150000        # a second selection part, none of the first
  python -m transferner.data.negatives --v2-fetch [--part 2]   # resumable, 16 at a time, into raw/negatives/openimages/plant_free_v2/
  python -m transferner.data.negatives --v2-audit [--follow]   # INT8 detector -> ops/negv2/audit/*.parquet
  python -m transferner.data.negatives --v2-sheets firing      # contact sheets -> ops/negv2/sheets/
  python -m transferner.data.negatives --v2-write              # manifests/negatives_v2.parquet
  python -m transferner.data.negatives --v2-owl --with-old     # GPU, queued: OWLv2 plant screen -> ops/negv2/owl/"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.config import data_root

PLANT_STUFF = {"tree", "grass", "bush", "plant-other", "flower", "leaves", "moss", "straw", "branch"}
# not plant labels, but usually turf or vegetated slopes: never plant-free (0.6 review: 6% of the first
# plant_free set were sports fields, which are lawns of detector genera)
MAYBE_PLANT_STUFF = {"playingfield", "hill", "mountain"}
FOOD_STUFF = {"fruit", "vegetable", "salad"}
PLANT_THINGS = {"potted plant", "banana", "apple", "orange", "broccoli", "carrot"}
OI_PLANT = "/m/05s2s"
OI_VEG = {"/m/07j7r": "Tree", "/m/0c9ph5": "Flower", "/m/08t9c_": "Grass", "/m/03fp41": "Houseplant", "/m/09t49": "Leaf",
          "/m/0hkmy": "Fern", "/m/0184yy": "Moss", "/m/01fnns": "Vegetation", "/m/02zr8": "Forest", "/m/0hnc1": "Woodland",
          "/m/01c7cq": "Grassland", "/m/025st_8": "Meadow", "/m/01y3fy": "Jungle", "/m/0fm3zh": "Flowerpot", "/m/02xwb": "Fruit",
          "/m/0f4s2w": "Vegetable", "/m/0brn2d": "Field", "/m/03d28y3": "Natural landscape"}
OI_SCENE = {"/m/02zr8", "/m/0hnc1", "/m/01c7cq", "/m/025st_8", "/m/01y3fy", "/m/01fnns"}
PLACES_VEG = ("forest", "forest_path", "forest_road", "field/wild", "field/cultivated", "field_road", "rainforest", "bamboo_forest",
              "swamp", "marsh", "pasture", "tree_farm", "orchard", "vineyard", "corn_field", "wheat_field", "rice_paddy", "hayfield",
              "botanical_garden", "formal_garden", "vegetable_garden", "japanese_garden", "topiary_garden", "yard", "lawn", "park",
              "creek", "river", "picnic_area", "campsite", "valley")


VG_PLANT = {"tree", "trees", "treeline", "bush", "bushes", "shrub", "shrubs", "shrubbery", "plant", "plants", "planter",
            "planters", "flower", "flowers", "hedge", "hedges", "weed", "weeds", "leaves", "leaf", "leafs", "leafy", "foliage",
            "grass", "grasses", "grassy", "grassland", "lawn", "vine", "vines", "ivy", "fern", "ferns", "moss", "branch",
            "branches", "twig", "twigs", "greenery", "vegetation", "rose", "roses", "daisy", "daisies", "tulip", "tulips",
            "sunflower", "sunflowers", "cactus", "bamboo", "pine", "pines", "blossom", "blossoms", "bloom", "blooms", "bouquet",
            "petal", "petals", "evergreen", "palm tree", "palm trees", "flowerpot"}
VG_NOT = {"design", "designs", "pattern", "print", "printed", "decal", "logo", "painting", "painted", "picture", "sticker",
          "graphic", "motif", "drawing", "image", "shadow", "shadows", "emblem", "decoration", "ornament", "magnet", "wallpaper",
          "embroidery", "fabric", "tattoo", "sign", "symbol", "icon", "shaped", "shape", "cartoon", "artwork", "art", "poster",
          "mural", "chair", "mower", "pineapple", "pineapples", "fake", "artificial", "plastic"}


def vg_plant_coco_ids(root: Path) -> dict[int, str]:
    """COCO image id -> the first plant-like Visual Genome object name on it (raw/visual_genome/json/)."""
    d = root / "raw/visual_genome/json"
    coco_of = {im["image_id"]: im["coco_id"] for im in json.loads((d / "image_data.json").read_text()) if im.get("coco_id")}
    out = {}
    for im in json.loads((d / "objects.json").read_text()):
        c = coco_of.get(im["image_id"])
        if c is None:
            continue
        for o in im["objects"]:
            for n in o.get("names", []):
                n = n.strip().lower()
                tok = set(re.findall(r"[a-z]+", n))
                if (tok & VG_PLANT or any(p in n for p in ("palm tree", "flower pot"))) and not tok & VG_NOT:
                    out[c] = n
                    break
            if c in out:
                break
    return out


def vg_audit(root: Path, m: pd.DataFrame) -> pd.DataFrame:
    if not (root / "raw/visual_genome/json/objects.json").exists():
        print("no raw/visual_genome/json/: VG audit skipped", flush=True)
        return m
    flagged = vg_plant_coco_ids(root)
    cid = m.path.str.extract(r"coco/(?:train|val)2017/0*(\d+)\.jpg$")[0].astype("Int64")
    hit = (m.source == "coco") & (m.kind == "plant_free") & cid.isin(set(flagged)).fillna(False).to_numpy(bool)
    m = m.copy()
    m.loc[hit, "kind"] = "plant_vg"
    names = pd.Series([flagged.get(int(c)) for c in cid[hit]]).value_counts().head(12).to_dict()
    print(f"VG audit: {int(hit.sum()):,} of {int(((m.source == 'coco') & m.kind.isin(['plant_free', 'plant_vg'])).sum()):,} COCO "
          f"plant_free frames carry a VG plant object -> plant_vg; by split {m[hit].split.value_counts().to_dict()}; "
          f"first names {names}", flush=True)
    return m


def split_of(key: str) -> str:
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def coco(root: Path) -> pd.DataFrame:
    d = root / "raw/negatives/coco"
    rows = []
    for split in ("train2017", "val2017"):
        stuff = json.loads((d / f"annotations/stuff_{split}.json").read_text())
        inst = json.loads((d / f"annotations/instances_{split}.json").read_text())
        sname = {c["id"]: c["name"] for c in stuff["categories"]}
        iname = {c["id"]: c["name"] for c in inst["categories"]}
        size = {im["id"]: (im["file_name"], im["width"] * im["height"], im.get("license", 0)) for im in inst["images"]}
        veg, food = {}, set()
        for a in stuff["annotations"]:
            n = sname[a["category_id"]]
            if n in PLANT_STUFF:
                veg[a["image_id"]] = veg.get(a["image_id"], 0) + a["area"]
            elif n in FOOD_STUFF or n in MAYBE_PLANT_STUFF:
                food.add(a["image_id"])                                   # excluded from plant_free and vegetation
        for a in inst["annotations"]:
            if iname[a["category_id"]] in PLANT_THINGS:
                food.add(a["image_id"])
        for i, (fn, area, lic) in size.items():
            v = veg.get(i, 0) / max(area, 1)
            kind = "plant_free" if (i not in veg and i not in food) else "vegetation" if v >= 0.5 and i not in food else None
            if kind:
                rows.append({"path": f"raw/negatives/coco/{split}/{fn}", "source": "coco", "kind": kind, "veg_frac": round(v, 3),
                             "license": f"coco:{lic}", "split": split_of(f"coco{i}")})
        del stuff, inst
    return pd.DataFrame(rows)


def places(root: Path) -> pd.DataFrame:
    d = root / "raw/negatives/places"
    cats = [l.split()[0][3:] for l in (d / "categories_places365.txt").read_text().splitlines()]
    val = pd.read_csv(d / "places365_val.txt", sep=" ", names=["file", "cat"])
    val["category"] = val.cat.map(lambda c: cats[c])
    keep = val[val.category.map(lambda c: any(c == p or c.startswith(p + "/") for p in PLACES_VEG))]
    return pd.DataFrame({"path": "raw/negatives/places/val_large/" + keep.file, "source": "places365", "kind": "vegetation",
                         "veg_frac": float("nan"), "license": "places365:research", "split": [split_of("pl" + f) for f in keep.file],
                         "category": keep.category})


def openimages_select(root: Path, per_kind: int, seed: int = 0) -> pd.DataFrame:
    d = root / "raw/negatives/openimages"
    boxable = pd.read_csv(d / "train-images-boxable-with-rotation.csv", usecols=["ImageID", "License", "Author", "OriginalLandingURL"])
    lab = pd.read_csv(d / "oidv7-train-annotations-human-imagelabels.csv", usecols=["ImageID", "LabelName", "Confidence"],
                      dtype={"Confidence": "float32"})
    lab = lab[lab.LabelName.isin(set(OI_VEG) | {OI_PLANT})]
    pos = lab[lab.Confidence > 0]
    neg_plant = set(lab[(lab.LabelName == OI_PLANT) & (lab.Confidence == 0)].ImageID)
    veg_pos = set(pos.ImageID)
    free = boxable[boxable.ImageID.isin(neg_plant - veg_pos)]
    scene = boxable[boxable.ImageID.isin(set(pos[pos.LabelName.isin(OI_SCENE)].ImageID))]
    out = []
    for kind, df in (("plant_free", free), ("vegetation", scene)):
        df = df.sample(min(per_kind, len(df)), random_state=seed)
        out.append(pd.DataFrame({"path": [f"raw/negatives/openimages/{kind}/{i}.jpg" for i in df.ImageID], "source": "openimages", "kind": kind,
                                 "veg_frac": float("nan"), "license": df.License.values, "split": [split_of("oi" + i) for i in df.ImageID],
                                 "image_id": df.ImageID.values, "author": df.Author.values, "url": df.OriginalLandingURL.values}))
        print(f"open images {kind}: {len(df):,} selected (of {len(free if kind == 'plant_free' else scene):,})", flush=True)
    return pd.concat(out, ignore_index=True)


UA = "transferner-research/0.1"
S3_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"


def oi_url(row) -> str:
    """The bucket URL of an Open Images photo; rows without an oi_split column are train photos (the D-044 selection)."""
    split = getattr(row, "oi_split", None)
    return S3_URL.format(split=split if isinstance(split, str) and split else "train", image_id=row.image_id)


def fetch(root: Path, df: pd.DataFrame, workers: int = 16) -> int:
    import urllib.request

    def one(row) -> bool:
        dst = root / row.path
        if dst.exists() and dst.stat().st_size > 0:
            return True
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = oi_url(row)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
                    data = r.read()
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                return True
            except Exception:
                time.sleep(2 + 4 * attempt)
        return False

    ok = 0
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, good in enumerate(ex.map(one, df.itertuples()), 1):
            ok += good
            if i % 2000 == 0:
                print(f"  {i:,}/{len(df):,} fetched ({ok:,} ok, {i / (time.time() - t0):.0f}/s)", flush=True)
    return ok


# ===================================================================================================== v2 (2026-11-30)
OI = "raw/negatives/openimages"
V2_DIR = "raw/negatives/openimages/plant_free_v2"
V2_OPS = "ops/negv2"
V2_DETECTOR = "bundle/0.9/detector_rg.tflite"
BOX_FIRE = 0.5                                                       # a candidate box at or above this objectness fires
CORE_PLANT = ("Plant", "Tree", "Flower", "Grass", "Houseplant", "Leaf", "Shrub (Plant)", "Flowering plant", "Woody plant",
              "Vegetation", "Botany", "Groundcover", "Grass family", "Lawn", "Garden", "Forest", "Plant community",
              "Terrestrial plant", "Annual plant", "Perennial plant", "Subshrub", "Wildflower", "Twig", "Branch",
              "Natural landscape", "Trunk (Tree)", "Palm tree", "Flowerpot", "Plant stem", "Herbaceous plant")
# core classes whose verified absence qualifies a photo for the screened tier
CORE_ABSENT = ("Tree", "Flower", "Houseplant", "Grass", "Leaf", "Shrub (Plant)", "Palm tree", "Flowerpot", "Garden",
               "Forest", "Lawn", "Grass family", "Vegetation", "Flowering plant", "Woody plant")
PRODUCE = ("Fruit", "Vegetable", "Natural foods", "Local food", "Produce", "Whole food", "Superfood", "Leaf vegetable",
           "Vegan nutrition", "Vegetarian food", "Berry", "Citrus", "Root vegetable", "Legume", "Nut", "Herb", "Salad")
BOX_ROOTS = ("Plant", "Fruit", "Vegetable")
BOX_EXTRA = ("Flowerpot", "Coconut", "Mushroom")
PLANT_WORDS = re.compile(
    r"\b(plants?|planting|planter|flora|floral|flowers?|flowering|florists?|floristry|blossoms?|blooms?|blooming|petals?|"
    r"buds?|bouquets?|ikebana|wreaths?|garlands?|leaf|leaves|leafy|foliage|trees?|treeline|shrubs?|shrubland|bush|bushes|"
    r"hedges?|herbs?|herbaceous|grass|grasses|grassland|grassy|lawns?|turf|meadows?|prairies?|savannas?|pastures?|hay|"
    r"haystacks?|straw|reeds?|sedges?|bamboo|vines?|vineyards?|ivy|ferns?|moss|mosses|lichens?|algae|seaweed|kelp|"
    r"cact\w*|succulents?|palms?|pines?|firs?|spruces?|cedars?|oaks?|maples?|willows?|birch|birches|elms?|cypress\w*|"
    r"junipers?|larch\w*|redwoods?|sequoias?|conifer\w*|evergreens?|deciduous|woody|woods|woodlands?|forests?|forestry|"
    r"jungles?|rainforests?|groves?|orchards?|plantations?|gardens?|gardening|gardener|botan\w*|horticultur\w*|arbor\w*|"
    r"bonsai|topiary|thickets?|undergrowth|vegetation|vegetables?|veggies?|fruits?|fruiting|berry|berries|nuts?|seeds?|"
    r"grains?|cereals?|crops?|harvest\w*|agricultur\w*|farms?|farming|farmland|farmhouse|fields?|weeds?|twigs?|branch|"
    r"branches|trunks?|roots?|bark|stems?|thorns?|pollen|sprouts?|seedlings?|saplings?|lettuce|cabbages?|salads?|spinach|"
    r"kale|celery|onions?|garlic|ginger|peppers?|chil(?:i|e|li)\w*|tomato\w*|potato\w*|carrots?|beans?|peas?|corn|maize|"
    r"wheat|rice|barley|oats?|rye|sorghum|millet|soy\w*|lentils?|legumes?|citrus|lemons?|limes?|oranges?|apples?|pears?|"
    r"peach\w*|plums?|cherry|cherries|apricots?|grapes?|bananas?|mangos?|mangoes|pineapples?|melons?|watermelons?|"
    r"cantaloupes?|kiwi\w*|avocados?|coconuts?|figs?|olives?|pomegranates?|papayas?|guavas?|lychees?|persimmons?|"
    r"quinces?|strawberr\w*|blueberr\w*|raspberr\w*|blackberr\w*|cranberr\w*|gourds?|squash\w*|pumpkins?|zucchini|"
    r"cucumbers?|eggplants?|aubergines?|radish\w*|turnips?|beets?|artichokes?|asparagus|broccoli|cauliflower|okra|yams?|"
    r"cassava|taro|mushrooms?|fung\w*|truffles?|tulips?|roses?|lily|lilies|daisy|daisies|orchids?|iris|irises|poppy|"
    r"poppies|asters?|thistles?|clovers?|dandelions?|sunflowers?|lavender\w*|lotus|magnolia\w*|hibiscus|peony|peonies|"
    r"daffodils?|narcissus|crocus\w*|hyacinth\w*|dahlias?|zinnias?|marigolds?|petunias?|pansy|pansies|violets?|"
    r"camellias?|azaleas?|rhododendron\w*|hydrangeas?|begonias?|geraniums?|chrysanth\w*|carnations?|gerberas?|agaves?|"
    r"aloe|yucca|sage|basil|mint|rosemary|thyme|parsley|cilantro|coriander|dill|oregano|tobacco|cannabis|hemp|"
    r"sugarcane|papyrus|wildflowers?|ecoregion|biome|habitat|ecosystem|nature|park|parks|parkland|yard|backyard|"
    r"courtyard|greenhouse|nursery|landscaping|landscape|countryside|rural|wilderness|hiking|trail|golf|soccer|football|"
    r"rugby|cricket|baseball|softball|lacrosse|croquet|polo|stadium|pitch|hill|hills|hillside|valley|plain|plains|steppe|"
    r"tundra|marsh|marshes|swamp|bog|fen|wetlands?|bayou|riparian|floodplain|vegetarian|vegan|superfood|produce|"
    r"natural foods|whole food|local food|garnish|spring \(season\)|autumn|bumblebees?|bees?|honeybees?|butterfl\w*|"
    r"soil|compost|mulch|headstone|cemetery|graveyard)\b", re.I)
TAXON_SUFFIX = re.compile(r"^[A-Z][a-z]+(ales|aceae)$")
# words PLANT_WORDS catches in names that are not plants and are not vegetated scenes (reviewed 2026-11-30)
NOT_PLANT = {"Crop top", "Polo shirt", "Water polo", "Pitch (music)", "Table football", "Wheel bug", "Plain weave",
             "Orange (Color)", "Violet (color)", "Lavender (Color)", "Peach (Color)", "Lilac (Color)", "Iris (Eye)",
             "Norwegian forest cat", "Baseball cap", "Trunk (Automobile)", "Trunks", "Bicycle stem", "Drinking straw",
             "Lotus (Automobile)", "Free reed aerophone", "Olive (Color)", "Lime (Color)", "Rose (Color)"}
# plant taxa and plant-covered things below the co-occurrence cut that the words miss (reviewed 2026-11-30)
PLANT_EXTRA = {"Thuya", "Teasel", "Chrysopogon zizanioides", "Hierochloe", "Coquelicot", "Fodder", "Ensete", "Lei",
               "Centrepiece", "Pocosin", "Pollinator", "Grazing", "Pergola", "Picnic", "Hay", "Thatching"}
STRATA = {   # scene/object strata for variety; a photo goes to the rarest one its labels hit
    "indoor_home": ("Room", "Living room", "Bedroom", "Bathroom", "Interior design", "Furniture", "Couch", "Bed", "Table",
                    "Chair", "Shelf", "Floor", "Flooring", "Wall", "Ceiling", "Home", "House", "Fireplace", "Lamp",
                    "Stairs", "Bookcase", "Hardwood", "Wood flooring", "Carpet", "Pillow", "Mirror", "Picture frame",
                    "Door", "Property", "Real estate", "Hotel", "Classroom", "Library", "Bathroom accessory"),
    "window_blind": ("Window", "Window blind", "Curtain", "Window covering", "Window treatment", "Daylighting", "Shade",
                     "Glass", "Transparent material", "Sash window"),
    "kitchen": ("Kitchen", "Countertop", "Cabinetry", "Kitchen appliance", "Home appliance", "Refrigerator", "Oven",
                "Stove", "Sink", "Tableware", "Dishware", "Cookware and bakeware", "Kitchen utensil", "Microwave oven",
                "Tap", "Plate", "Bowl", "Cup", "Mug", "Serveware"),
    "food_drink": ("Food", "Dish", "Cuisine", "Baked goods", "Meat", "Seafood", "Dessert", "Cake", "Fast food", "Pizza",
                   "Bread", "Drink", "Coffee (drink)", "Cookie", "Ice cream", "Sweetness", "Snack", "Breakfast", "Junk food",
                   "Alcoholic beverage", "Beer", "Wine", "Cocktail", "Coffee cup", "Sushi", "Pasta", "Sandwich",
                   "Hamburger", "Cheese", "Egg", "Chocolate", "Candy", "Confectionery", "Baking", "Recipe",
                   "Ingredient", "Meal", "Lunch", "Brunch", "Frozen dessert", "Pastry", "Fish (Food)"),
    "office_tech": ("Office", "Computer", "Laptop", "Desk", "Electronics", "Electronic device", "Technology", "Gadget",
                    "Display device", "Computer monitor", "Computer keyboard", "Mobile phone", "Telephone",
                    "Smartphone", "Television", "Personal computer", "Camera", "Office supplies", "Machine",
                    "Engineering", "Electronic engineering", "Cable", "Electrical wiring", "Screen"),
    "street_urban": ("Street", "Road", "City", "Urban area", "Town", "Downtown", "Sidewalk", "Neighbourhood", "Metropolis",
                     "Infrastructure", "Traffic", "Lane", "Asphalt", "Road surface", "Alley", "Pedestrian", "Pedestrian crossing",
                     "Intersection", "Parking", "Parking lot", "Street light", "Traffic light", "Traffic sign",
                     "Signage", "Sign", "Billboard", "Cityscape", "Skyline", "Night", "Metropolitan area", "Public space"),
    "building": ("Building", "Architecture", "Facade", "Skyscraper", "Tower", "Church", "Ruins", "Bridge (structure)", "Monument",
                 "Castle", "Palace", "Temple", "Place of worship", "Commercial building", "Mixed-use", "Condominium",
                 "Apartment", "Tower block", "Landmark", "Historic site", "Arch", "Dome (Architecture)", "Roof", "Airport",
                 "Metro station", "Train station", "Chapel", "Cathedral", "Medieval architecture", "Classical architecture"),
    "vehicle": ("Vehicle", "Car", "Land vehicle", "Motor vehicle", "Truck", "Bus", "Train", "Bicycle", "Motorcycle",
                "Aircraft", "Airplane", "Boat", "Ship", "Watercraft", "Wheel", "Tire", "Automotive design", "Vintage car",
                "Classic car", "Sports car", "Auto part", "Rolling stock", "Locomotive", "Tram", "Van", "Aviation",
                "Rim", "Automotive tire", "Family car", "Bicycle wheel"),
    "people": ("Person", "Human face", "Man", "Woman", "Girl", "Boy", "Child", "Smile", "Portrait", "Selfie",
               "Facial expression", "Toddler", "Baby", "Human hair", "Human head", "Beard", "Glasses", "Eyewear",
               "Hairstyle", "Forehead", "Human body", "Human hand", "Human eye", "Human nose", "Human mouth", "Human arm"),
    "event_crowd": ("Event", "Crowd", "Performance", "Concert", "Stage", "Fun", "Party", "Wedding", "Ceremony",
                    "Audience", "Festival", "Performing arts", "Entertainment", "Musician", "Music", "Musical instrument",
                    "Guitar", "Dance", "Team", "Parade", "Conversation", "Meeting", "Seminar", "Conference hall",
                    "Rock concert", "Public speaking", "Graduation"),
    "clothing": ("Clothing", "Fashion", "Footwear", "Dress", "Shoe", "T-shirt", "Jeans", "Suit", "Fashion accessory",
                 "Jewellery", "Hat", "Costume", "Uniform", "Outerwear", "Bag", "Handbag", "Textile", "Fashion design",
                 "Sleeve", "Jacket", "Sneakers"),
    "animal": ("Animal", "Mammal", "Bird", "Dog", "Cat", "Horse", "Fish", "Reptile", "Wildlife", "Pet", "Carnivore",
               "Vertebrate", "Canidae", "Felidae", "Dog breed", "Marine biology", "Underwater", "Cattle", "Primate",
               "Snout", "Whiskers", "Fur", "Beak", "Feather", "Insect", "Invertebrate", "Arthropod", "Turtle", "Lizard",
               "Zoo", "Seabird", "Water bird", "Duck", "Small to medium-sized cats", "Livestock"),
    "water": ("Water", "Sea", "Ocean", "Lake", "River", "Coast", "Wind wave", "Waterfall", "Swimming pool", "Harbor", "Port",
              "Marina", "Water resources", "Body of water", "Waterway", "Water transportation", "Wind wave", "Beach",
              "Shore", "Reef", "Coral reef", "Water feature", "Fountain", "Pier", "Dock"),
    "sky_weather": ("Sky", "Cloud", "Sunset", "Sunrise", "Atmosphere", "Horizon", "Moon", "Astronomical object", "Fog",
                    "Dusk", "Dawn", "Afterglow", "Red sky at morning", "Daytime", "Calm", "Cumulus", "Evening", "Morning",
                    "Lightning", "Storm", "Rain", "Thunderstorm", "Star", "Outer space", "Mist", "Haze", "Fireworks"),
    "snow_ice": ("Snow", "Ice", "Winter", "Glacier", "Freezing", "Frost", "Skiing", "Ski", "Snowboarding",
                 "Winter sport", "Ice cap", "Polar ice cap", "Arctic", "Iceberg", "Snowman", "Ice skating", "Ski Equipment"),
    "rock_sand": ("Rock", "Sand", "Desert", "Cliff", "Canyon", "Cave", "Geology", "Formation", "Bedrock", "Volcano",
                  "Badlands", "Outcrop", "Escarpment", "Aeolian landform", "Erg", "Dune", "Stone", "Boulder",
                  "Mountain", "Mountain range", "Massif", "Ridge", "Summit", "Terrain", "Landform", "Wadi"),
    "sport": ("Sports", "Sports equipment", "Ball (Object)", "Basketball (Sport)", "Basketball (Ball)", "Tennis",
              "Swimming", "Gym", "Skateboarding", "Surfing", "Cycling", "Racing", "Martial arts", "Athlete", "Player",
              "Ball game", "Team sport", "Physical fitness", "Exercise", "Recreation", "Boxing", "Skateboard", "Racket",
              "Bowling", "Climbing", "Motorsport", "Basketball court", "Wrestling", "Ice hockey", "Basketball player"),
    "objects": ("Product", "Tool", "Bottle", "Clock", "Watch", "Box", "Plastic", "Metal", "Wood", "Book", "Paper",
                "Container", "Cosmetics", "Personal care", "Lighting", "Toy", "Weapon", "Coin", "Collection",
                "Household hardware", "Kitchenware", "Doll", "Figurine", "Stuffed toy", "Candle", "Vase", "Sculpture",
                "Statue", "Still life photography", "Macro photography"),
    "art_text": ("Drawing", "Painting", "Art", "Illustration", "Cartoon", "Text", "Font", "Poster", "Screenshot",
                 "Handwriting", "Sketch", "Graphic design", "Logo", "Document", "Graphics", "Child art", "Visual arts",
                 "Modern art", "Calligraphy", "Comics", "Fiction", "Animation", "Map", "Diagram", "Brand", "Label",
                 "Pattern", "Design", "Number", "Advertising", "Paper product", "Publication"),
}
STRATA_CAP = {"art_text": 0.03}                                       # share of the new frames at most
PERSON_CAP = 0.3                    # verified "Person" frames per stratum at most (where the stratum has enough others)
PERSON_STRATA = {"people", "event_crowd", "clothing"}                 # strata whose subject is people: no cap


def box_plant_classes(hierarchy: dict, names: dict) -> dict[str, str]:
    """MID -> name for the boxable plant classes: the Plant, Fruit and Vegetable subtrees plus BOX_EXTRA."""
    out = {}

    def walk(node, inside):
        nm = names.get(node["LabelName"], node["LabelName"])
        inside = inside or nm in BOX_ROOTS
        if inside or nm in BOX_EXTRA:
            out[node["LabelName"]] = nm
        for c in node.get("Subcategory", []):
            walk(c, inside)
    walk(hierarchy, False)
    return out


def word_plant_classes(names: pd.Series, genera: set[str] = frozenset(), common: set[str] = frozenset()) -> pd.Series:
    """Per class name, why it is plant-related by name ('' if not): 'word', 'taxon' (-ales/-aceae), 'genus', 'common'."""
    def why(n: str) -> str:
        if n in NOT_PLANT:
            return ""
        if n in PLANT_EXTRA:
            return "extra"
        if PLANT_WORDS.search(n):
            return "word"
        if TAXON_SUFFIX.match(n):
            return "taxon"
        first = n.split(" ")[0].split("(")[0]
        if first in genera and (n == first or n[len(first):len(first) + 1] == " " and n.split(" ")[1][:1].islower()):
            return "genus"
        if n.lower() in common:
            return "common"
        return ""
    return names.map(why)


def cooccurrence(img: np.ndarray, lab: np.ndarray, pos: np.ndarray, n_cls: int, core: np.ndarray,
                 produce: np.ndarray) -> pd.DataFrame:
    """Per class (index), among the photos it is verified present on: n, and the share that also carry a verified
    core plant class (p_core) or produce class (p_produce)."""
    img, lab = img[pos], lab[pos]
    n_img = int(img.max()) + 1 if len(img) else 0
    has_core = np.zeros(n_img, bool)
    has_core[img[np.isin(lab, core)]] = True
    has_prod = np.zeros(n_img, bool)
    has_prod[img[np.isin(lab, produce)]] = True
    ok = lab >= 0
    n = np.bincount(lab[ok], minlength=n_cls)
    pc_ = np.bincount(lab[ok], weights=has_core[img[ok]], minlength=n_cls)
    pp = np.bincount(lab[ok], weights=has_prod[img[ok]], minlength=n_cls)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"n": n, "p_core": pc_ / n, "p_produce": pp / n})


def oi_plant_classes(cls: pd.DataFrame, hierarchy: dict, co: pd.DataFrame | None, genera: set[str] = frozenset(),
                     common: set[str] = frozenset(), min_n: int = 100, core_share: float = 0.7,
                     produce_share: float = 0.6) -> pd.DataFrame:
    """cls: LabelName, DisplayName (row i = class index i). Returns the plant-related classes with the reason."""
    names = dict(zip(cls.LabelName, cls.DisplayName))
    box = box_plant_classes(hierarchy, names)
    why = word_plant_classes(cls.DisplayName, genera, common).to_numpy(object)
    why = np.where(cls.LabelName.isin(set(box)).to_numpy(), "box", why)
    core_names = set(CORE_PLANT) | set(PRODUCE)
    why = np.where((why == "") & cls.DisplayName.isin(core_names).to_numpy(), "core", why)
    if co is not None:
        big = (co.n >= min_n).to_numpy()
        why = np.where((why == "") & big & (co.p_core >= core_share).to_numpy(), "cooc_plant", why)
        why = np.where((why == "") & big & (co.p_produce >= produce_share).to_numpy(), "cooc_produce", why)
    why = np.where(cls.DisplayName.isin(NOT_PLANT).to_numpy(), "", why)
    out = cls.assign(why=why)
    if co is not None:
        out = out.assign(n=co.n.to_numpy(), p_core=co.p_core.round(3).to_numpy(), p_produce=co.p_produce.round(3).to_numpy())
    return out[out.why != ""].reset_index(drop=True)


def assign_strata(labels: pd.Series, strata: dict = STRATA) -> pd.Series:
    """labels: per photo a list of class names (verified present first, then machine). Each photo goes to the rarest
    stratum its labels hit (by how many photos hit it), else 'other'."""
    hit = {s: set(v) for s, v in strata.items()}
    hits = labels.map(lambda ls: [s for s, v in hit.items() if not v.isdisjoint(ls)])
    count = pd.Series([s for h in hits for s in h]).value_counts().to_dict()
    return hits.map(lambda h: min(h, key=lambda s: (count[s], s)) if h else "other")


def quotas(avail: dict[str, int], n: int, caps: dict[str, int] | None = None) -> dict[str, int]:
    """Water-filling: every stratum gets the same share of n, a stratum with fewer photos (or a lower cap) gives its
    unused share to the others. Sum = min(n, total available)."""
    caps = caps or {}
    lim = {s: min(a, caps.get(s, a)) for s, a in avail.items()}
    q, left, open_ = {}, n, set(lim)
    while open_ and left > 0:
        share = left / len(open_)
        small = {s for s in open_ if lim[s] <= share}
        if not small:
            base = int(left // len(open_))
            extra = left - base * len(open_)
            for i, s in enumerate(sorted(open_, key=lambda s: (-lim[s], s))):
                q[s] = base + (1 if i < extra else 0)
            left = 0
            break
        for s in small:
            q[s] = lim[s]
            left -= lim[s]
        open_ -= small
    return {s: q.get(s, 0) for s in avail}


def stratified_pick(df: pd.DataFrame, n: int, seed: int = 52, cap_share: dict | None = None) -> pd.DataFrame:
    """df: image_id, stratum, tier ('verified' before 'screened'). Picks n rows by quotas(); within a stratum all
    verified photos first, then screened, each in a seeded random order. Returned shuffled (the download order, so
    the first frames on disk are a random sample)."""
    cap_share = STRATA_CAP if cap_share is None else cap_share
    avail = df.stratum.value_counts().to_dict()
    q = quotas(avail, n, {s: int(c * n) for s, c in cap_share.items()})
    rank = {"verified": 0, "screened": 1, "machine": 2}
    d = df.assign(_r=np.random.default_rng(seed).random(len(df)), _t=df.tier.map(rank).fillna(3))
    d = d.sort_values(["stratum", "_t", "_r"])
    if "human" in d.columns:                     # people in at most PERSON_CAP of a stratum whose subject is not people
        person = d.human.map(lambda h: "Person" in h).to_numpy() & ~d.stratum.isin(PERSON_STRATA).to_numpy()
        n_other = d[~person].groupby("stratum").size().reindex(list(q), fill_value=0)
        p_avail = d[person].groupby("stratum").size().reindex(list(q), fill_value=0)
        n_pers = {s: max(int(PERSON_CAP * q[s]), q[s] - int(n_other[s])) if s not in PERSON_STRATA else q[s] for s in q}
        n_oth = {s: q[s] - min(n_pers[s], int(p_avail[s])) for s in q}
        dp, do = d[person], d[~person]
        take_p = dp.groupby("stratum").cumcount().to_numpy() < dp.stratum.map(n_pers).to_numpy(dtype=float)
        take_o = do.groupby("stratum").cumcount().to_numpy() < do.stratum.map(n_oth).to_numpy(dtype=float)
        d = pd.concat([dp[take_p], do[take_o]])
        d = d.sort_values(["stratum", "_t", "_r"])
    d = d[d.groupby("stratum").cumcount().to_numpy() < d.stratum.map(q).to_numpy(dtype=float)]
    return d.drop(columns=["_r", "_t"]).sample(frac=1, random_state=seed).reset_index(drop=True)


def _read_csv(path: Path, cols: list[str], types: dict | None = None):
    import pyarrow as pa
    import pyarrow.csv as pacsv
    t = {c: pa.string() for c in cols}
    t.update(types or {})
    return pacsv.read_csv(path, read_options=pacsv.ReadOptions(block_size=64 << 20),
                          convert_options=pacsv.ConvertOptions(include_columns=cols, column_types=t))


def _stream_ids(path: Path, keep_labels: set[str], only_ids=None, min_conf: float | None = None,
                block: int = 64 << 20) -> set[str]:
    """ImageIDs of a large (ImageID, ..., LabelName[, Confidence]) CSV with any row in keep_labels, streamed."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    cols = ["ImageID", "LabelName"] + (["Confidence"] if min_conf is not None else [])
    types = {"ImageID": pa.string(), "LabelName": pa.string(), "Confidence": pa.float32()}
    r = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=block),
                       convert_options=pacsv.ConvertOptions(include_columns=cols, column_types={c: types[c] for c in cols}))
    ks = pa.array(sorted(keep_labels), pa.string())
    ids = pa.array(sorted(only_ids), pa.string()) if only_ids is not None else None
    out = set()
    for b in r:
        m = pc.is_in(b.column("LabelName"), value_set=ks)
        if min_conf is not None:
            m = pc.and_(m, pc.greater_equal(b.column("Confidence"), min_conf))
        if ids is not None:
            m = pc.and_(m, pc.is_in(b.column("ImageID"), value_set=ids))
        out.update(b.column("ImageID").filter(m).to_pylist())
    return out


def _stream_rows(path: Path, only_ids: set[str], labels: set[str], min_conf: float, block: int = 64 << 20) -> pd.DataFrame:
    """(ImageID, LabelName) rows of a machine-label CSV for the given photos and labels at Confidence >= min_conf."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    r = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=block), convert_options=pacsv.ConvertOptions(
        include_columns=["ImageID", "LabelName", "Confidence"],
        column_types={"ImageID": pa.string(), "LabelName": pa.string(), "Confidence": pa.float32()}))
    ids, ls = pa.array(sorted(only_ids), pa.string()), pa.array(sorted(labels), pa.string())
    parts = []
    for b in r:
        m = pc.and_(pc.and_(pc.is_in(b.column("ImageID"), value_set=ids), pc.is_in(b.column("LabelName"), value_set=ls)),
                    pc.greater_equal(b.column("Confidence"), min_conf))
        parts.append(pa.Table.from_batches([b]).filter(m).select(["ImageID", "LabelName"]).to_pandas())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ImageID", "LabelName"])


def oi_files(root: Path) -> dict:
    """Per Open Images split: human labels, machine labels, boxes, image list (all on disk; see --v2-select)."""
    d, p = root / OI, root / "raw/openimages_plants"
    return {
        "train": dict(human=d / "oidv7-train-annotations-human-imagelabels.csv",
                      machine=d / "oidv7-train-annotations-machine-imagelabels.csv",
                      boxes=p / "train-annotations-bbox.csv", images=d / "train-images-boxable-with-rotation.csv"),
        "validation": dict(human=p / "validation-annotations-human-imagelabels.csv",
                           machine=d / "oidv7-val-annotations-machine-imagelabels.csv",
                           boxes=p / "validation-annotations-bbox.csv", images=p / "validation-images-with-rotation.csv"),
        "test": dict(human=d / "oidv7-test-annotations-human-imagelabels.csv",
                     machine=d / "oidv7-test-annotations-machine-imagelabels.csv",
                     boxes=d / "test-annotations-bbox.csv", images=d / "test-images-with-rotation.csv"),
    }


def v2_select(root: Path, n: int, seed: int = 52, machine_tier: bool = True, exclude: set[str] = frozenset(),
              part: int = 1, log=print) -> pd.DataFrame:
    """Select up to n new plant_free photos (all tiers, stratified), none of `exclude`; writes
    ops/negv2/selection.parquet (part 1) or appends to it (later parts: the rows already there stay as they are)
    and ops/negv2/plant_classes.csv. Peak memory ~8 GB (the 61M label rows as dictionary codes)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    t0 = time.time()
    ops = root / V2_OPS
    ops.mkdir(parents=True, exist_ok=True)
    files = oi_files(root)
    cls = pd.read_csv(root / OI / "oidv7-class-descriptions.csv")
    cidx = {m: i for i, m in enumerate(cls.LabelName)}
    hierarchy = json.loads((root / OI / "bbox_labels_600_hierarchy.json").read_text())
    # human-verified labels of all three splits, as integer codes
    tabs, split_of_tab = [], []
    for s, f in files.items():
        t = _read_csv(f["human"], ["ImageID", "LabelName", "Confidence"], {"Confidence": pa.float32()})
        tabs.append(t)
        split_of_tab.append((s, t.num_rows))
        log(f"  human labels {s}: {t.num_rows:,} rows ({time.time() - t0:.0f} s)")
    t = pa.concat_tables(tabs)
    del tabs
    enc = pc.dictionary_encode(t.column("ImageID").combine_chunks())
    img = enc.indices.to_numpy().astype(np.int32)
    ids = np.asarray(enc.dictionary.to_pylist(), dtype=object)
    del enc
    lenc = pc.dictionary_encode(t.column("LabelName").combine_chunks())
    lut = np.array([cidx.get(m, -1) for m in lenc.dictionary.to_pylist()], np.int32)
    lab = lut[lenc.indices.to_numpy()]
    pos = t.column("Confidence").to_numpy() > 0.5
    n_train = split_of_tab[0][1]
    del t, lenc
    log(f"  {len(ids):,} photos with human labels ({time.time() - t0:.0f} s)")
    by_name = {nm: cidx[m] for m, nm in zip(cls.LabelName, cls.DisplayName)}
    core = np.array([by_name[c] for c in CORE_PLANT if c in by_name])
    produce = np.array([by_name[c] for c in PRODUCE if c in by_name])
    tr = np.arange(len(img)) < n_train
    co = cooccurrence(img[tr], lab[tr], pos[tr], len(cls), core, produce)
    sp = pd.read_parquet(root / "manifests/species.parquet", columns=["genus", "common_name"])
    genera = set(sp.genus.dropna())
    common = {c.lower() for c in sp.common_name.dropna() if len(c) > 3}
    plant = oi_plant_classes(cls, hierarchy, co, genera, common)
    plant.to_csv(ops / "plant_classes.csv", index=False)
    log(f"  plant-related classes: {len(plant):,} ({plant.why.value_counts().to_dict()})")
    is_plant = np.zeros(len(cls) + 1, bool)
    is_plant[[cidx[m] for m in plant.LabelName]] = True
    lab_p = is_plant[lab]                                              # lab -1 indexes the trailing False
    n_img = len(ids)
    plant_pos = np.zeros(n_img, bool)
    plant_pos[img[pos & lab_p]] = True
    plant_abs = np.zeros(n_img, bool)
    plant_abs[img[~pos & (lab == by_name["Plant"])]] = True
    core_abs = np.zeros(n_img, bool)
    core_abs[img[~pos & np.isin(lab, [by_name[c] for c in CORE_ABSENT if c in by_name])]] = True
    tier = np.where(plant_abs, "verified", np.where(core_abs, "screened", "machine" if machine_tier else ""))
    tier[plant_pos] = ""
    log(f"  verified-absent Plant {plant_abs.sum():,}; core class absent (no Plant label) {(core_abs & ~plant_abs).sum():,}; "
        f"after plant-related positives: verified {(tier == 'verified').sum():,}, screened {(tier == 'screened').sum():,}, "
        f"machine {(tier == 'machine').sum():,}")
    cand = set(ids[tier != ""])
    # photos on the bucket, with licence and author
    meta = []
    for s, f in files.items():
        m = _read_csv(f["images"], ["ImageID", "License", "Author", "OriginalLandingURL"]).to_pandas()
        meta.append(m[m.ImageID.isin(cand)].assign(oi_split=s))
    meta = pd.concat(meta, ignore_index=True).drop_duplicates("ImageID")
    cand &= set(meta.ImageID)
    log(f"  on the bucket: {len(cand):,}")
    # plant boxes (IsDepiction included) and machine labels
    plant_mids = set(plant.LabelName)
    drop = set()
    for s, f in files.items():
        b = _stream_ids(f["boxes"], plant_mids, cand)
        m = _stream_ids(f["machine"], plant_mids, cand)
        log(f"  {s}: plant boxes on {len(b):,}, plant machine labels on {len(m):,} candidates ({time.time() - t0:.0f} s)")
        drop |= b | m
    old = pd.read_parquet(root / "manifests/negatives.parquet", columns=["image_id"]).image_id.dropna()
    oip = root / "manifests/openimages_plants_images.parquet"
    used = set(old) | (set(pd.read_parquet(oip, columns=["image_id"]).image_id) if oip.exists() else set())
    keep = cand - drop - used - set(exclude)
    log(f"  dropped {len(cand & drop):,} (plant box or machine label), {len((cand - drop) & used):,} already used; "
        f"{len(keep):,} left")
    row = pd.Series(np.arange(n_img), index=ids)
    kidx = row.loc[sorted(keep)].to_numpy()
    kmask = np.zeros(n_img, bool)
    kmask[kidx] = True
    # labels per kept photo: verified present (most frequent first), then machine labels >= 0.7 for the strata
    sel_rows = kmask[img] & pos & (lab >= 0)
    hp = pd.DataFrame({"i": img[sel_rows], "c": lab[sel_rows]})
    freq = co.n.to_numpy()
    hp = hp.assign(f=-freq[hp.c.to_numpy()]).sort_values(["i", "f"])
    names = cls.DisplayName.to_numpy()
    human = hp.groupby("i").c.agg(lambda c: [names[k] for k in c])
    del img, lab, pos, hp
    strata_mids = {cls.LabelName[by_name[nm]] for v in STRATA.values() for nm in v if nm in by_name}
    mrows = []
    for s, f in files.items():
        mrows.append(_stream_rows(f["machine"], keep, strata_mids, 0.7))
    mach = pd.concat(mrows, ignore_index=True)
    mach["name"] = mach.LabelName.map(dict(zip(cls.LabelName, cls.DisplayName)))
    mach = mach.groupby("ImageID").name.agg(list)
    kid = ids[kidx]
    df = pd.DataFrame({"image_id": kid, "tier": tier[kidx]})
    hl = human.reindex(kidx).to_numpy()
    df["human"] = [h if isinstance(h, list) else [] for h in hl]
    ml = mach.reindex(kid).to_numpy()
    df["machine"] = [m if isinstance(m, list) else [] for m in ml]
    df["stratum"] = assign_strata(df.human.map(lambda h: h) + df.machine)
    missing = sorted({nm for v in STRATA.values() for nm in v} - set(by_name))
    log(f"  strata names not in the vocabulary ({len(missing)}): {missing}")
    sel = stratified_pick(df, n, seed)
    sel = sel.merge(meta, left_on="image_id", right_on="ImageID", how="left")
    out = pd.DataFrame({
        "path": [f"{V2_DIR}/{i}.jpg" for i in sel.image_id], "source": "openimages", "kind": "plant_free",
        "veg_frac": float("nan"), "license": sel.License.values, "split": [split_of("oi" + i) for i in sel.image_id],
        "category": sel.stratum.values, "image_id": sel.image_id.values, "author": sel.Author.values,
        "url": sel.OriginalLandingURL.values, "tier": sel.tier.values, "oi_split": sel.oi_split.values,
        "oi_labels": ["|".join(h[:12]) for h in sel.human],
        "oi_machine": ["|".join(m[:8]) for m in sel.machine]})
    out["part"] = part
    log(f"selected {len(out):,} of {len(df):,} ({time.time() - t0:.0f} s), part {part}")
    log(composition(out, df))
    dst = ops / "selection.parquet"
    if part > 1:
        prev = pd.read_parquet(dst)
        assert not set(prev.image_id) & set(out.image_id), "a later part repeats a photo"
        out = pd.concat([prev.assign(part=prev.get("part", 1)), out], ignore_index=True)
    tmp = dst.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(dst)
    log(f"-> {dst}: {len(out):,} rows")
    return out


def composition(sel: pd.DataFrame, pool: pd.DataFrame | None = None) -> str:
    """Text report: per stratum (pool, selected by tier), top labels by share of the selected frames."""
    lines = []
    tab = sel.groupby(["category", "tier"]).size().unstack(fill_value=0)
    if pool is not None:
        tab.insert(0, "pool", pool.stratum.value_counts())
    tab["share"] = (sel.category.value_counts() / len(sel)).round(4)
    lines.append(tab.sort_values("share", ascending=False).to_string())
    lab = pd.Series([x for s in sel.oi_labels for x in s.split("|") if x]).value_counts()
    lines.append("top verified-present labels, share of selected frames: " +
                 ", ".join(f"{k} {v / len(sel):.1%}" for k, v in lab.head(30).items()))
    lines.append(f"tiers {sel.tier.value_counts().to_dict()}; OI splits {sel.oi_split.value_counts().to_dict()}; "
                 f"our splits {sel.split.value_counts().to_dict()}; no verified-present label: "
                 f"{(sel.oi_labels == '').mean():.1%}")
    return "\n".join(lines)


def v2_audit(root: Path, sel: pd.DataFrame, tflite: Path, threads: int = 4, chunk: int = 2000, follow: bool = False,
             done_flag: Path | None = None, limit: int | None = None, log=print) -> int:
    """Score the selected frames on disk with the INT8 app graph (box_rules.int8_dump), chunk by chunk, into
    ops/negv2/audit/<n>.parquet (path, presence, box_max, n_fire_boxes, top box xyxy / size). Resumable; with
    follow, waits for new files until done_flag exists and nothing is left."""
    from ..eval.box_rules import int8_dump
    out = root / V2_OPS / "audit"
    out.mkdir(parents=True, exist_ok=True)
    size = json.loads(tflite.with_suffix(".json").read_text())["size"]
    n_done = 0
    while True:
        done = set(audited(root).path) if any(out.glob("*.parquet")) else set()
        todo = [p for p in sel.path if p not in done and (root / p).exists()]
        if limit is not None:
            todo = todo[:max(limit - n_done, 0)]
        for k in range(0, len(todo), chunk):
            paths = todo[k:k + chunk]
            try:
                z = int8_dump(root, tflite, paths, threads, log=lambda *a: None)
                good = paths
            except Exception:                                          # a broken file: score one by one, skip it
                good, zs = [], []
                for p in paths:
                    try:
                        zs.append(int8_dump(root, tflite, [p], threads, log=lambda *a: None))
                        good.append(p)
                    except Exception as e:
                        log(f"  audit skip {p}: {type(e).__name__}: {e}")
                if not good:
                    continue
                off = np.cumsum([0] + [len(x["presence"]) for x in zs[:-1]])
                z = dict(img=np.concatenate([x["img"] + o for x, o in zip(zs, off)]),
                         score=np.concatenate([x["score"] for x in zs]), box=np.concatenate([x["box"] for x in zs]),
                         presence=np.concatenate([x["presence"] for x in zs]))
            rows = per_photo(z, len(good), size)
            rows.insert(0, "path", good)
            rows.to_parquet(out / f"{int(time.time() * 1000)}-{os.getpid()}.parquet", index=False)
            n_done += len(good)
            log(f"  audit {n_done:,} scored this run ({(rows.fire).mean():.1%} of this chunk fire)")
        if limit is not None and n_done >= limit:
            break
        if not follow or (done_flag is not None and done_flag.exists() and not todo):
            break
        if not todo:
            time.sleep(60)
    return n_done


def per_photo(z: dict, n: int, size: int, presence_thr: float | None = None) -> pd.DataFrame:
    """Reduce an int8_dump to one row per photo: presence, the highest candidate box and how many reach BOX_FIRE."""
    thr = presence_thr if presence_thr is not None else presence_boxes()
    img, score, box = np.asarray(z["img"]), np.asarray(z["score"], float), z["box"]
    best = np.full(n, -1.0)
    np.maximum.at(best, img, score)
    arg = np.full(n, -1)
    order = np.lexsort((-score, img))                                  # by photo, highest score first
    first = np.r_[True, img[order][1:] != img[order][:-1]] if len(order) else np.zeros(0, bool)
    arg[img[order][first]] = order[first]
    nf = np.bincount(img[score >= BOX_FIRE], minlength=n)
    bx = np.where(arg[:, None] >= 0, box[np.maximum(arg, 0)] / size, np.nan)
    pres = np.asarray(z["presence"], float)
    return pd.DataFrame({"presence": pres.round(5), "box_max": best.round(5), "n_fire_boxes": nf,
                         "x0": bx[:, 0], "y0": bx[:, 1], "x1": bx[:, 2], "y1": bx[:, 3],
                         "fire": (pres >= thr) | (best >= BOX_FIRE)})


def presence_boxes(root: Path | None = None) -> float:
    """The shipped box gate (bundle tuning.json presence_boxes; 0.5233 in bundles 0.8 and 0.9)."""
    try:
        root = root or data_root()
        return float(json.loads((root / Path(V2_DETECTOR).parent / "tuning.json").read_text())["presence_boxes"])
    except Exception:
        return 0.5233


def audited(root: Path) -> pd.DataFrame:
    fs = sorted((root / V2_OPS / "audit").glob("*.parquet"))
    if not fs:
        return pd.DataFrame(columns=["path", "presence", "box_max", "n_fire_boxes", "x0", "y0", "x1", "y1", "fire"])
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).drop_duplicates("path", keep="last")


def contact_sheets(root: Path, df: pd.DataFrame, out: Path, tag: str, cols: int = 3, rows: int = 3,
                   tile: int = 512) -> list[Path]:
    """Grids of frames (squashed to tile x tile as the app squashes its frames), the highest box in red when it
    reaches BOX_FIRE, and 'k presence box id' under each."""
    from PIL import Image, ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    per, paths = cols * rows, []
    for s in range(0, len(df), per):
        sheet = Image.new("RGB", (cols * tile, rows * (tile + 22)), "white")
        dr = ImageDraw.Draw(sheet)
        for j, r in enumerate(df.iloc[s:s + per].itertuples()):
            x, y = (j % cols) * tile, (j // cols) * (tile + 22)
            try:
                im = Image.open(root / r.path).convert("RGB").resize((tile, tile))
            except Exception:
                continue
            sheet.paste(im, (x, y))
            if r.box_max >= BOX_FIRE and np.isfinite(r.x0):
                dr.rectangle([x + r.x0 * tile, y + r.y0 * tile, x + r.x1 * tile, y + r.y1 * tile], outline="red", width=3)
            dr.text((x + 4, y + tile + 4), f"{s + j}  p{r.presence:.2f}  b{r.box_max:.2f}  {r.image_id}", fill="black")
        p = out / f"{tag}_{s // per:02d}.jpg"
        sheet.save(p, quality=88)
        paths.append(p)
    return paths


OWL_PROMPTS = ("a tree", "a plant", "a bush", "grass", "a flower", "leaves", "a potted plant", "a palm tree", "a hedge",
               "ivy on a wall")


def v2_owl(root: Path, paths: list[str], device: str = "cuda", batch: int = 16, workers: int = 8, chunk: int = 2048,
           min_score: float = 0.1, threads: int = 8, log=print) -> int:
    """GPU screen (D-033's labeler, OWLv2 base, at 960 px): plant prompts over frames; per frame the best box score
    (owl_max), its prompt and box, and how many boxes reach 0.2 / 0.3. Resumable: ops/negv2/owl/part-*.parquet."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    from ..utils.config import load
    from .pseudo_boxes import Images, boxes_for
    name = load("detector")["labels"]["pseudo_labeler"]
    out = root / V2_OPS / "owl"
    out.mkdir(parents=True, exist_ok=True)
    if device == "cpu":
        torch.set_num_threads(threads)
    seen = set(owl_screened(root).path)
    todo = [p for p in paths if p not in seen and (root / p).exists()]
    log(f"OWL screen: {len(paths) - len(todo):,} done, {len(todo):,} to go on {device}")
    proc = Owlv2Processor.from_pretrained(name)
    model = Owlv2ForObjectDetection.from_pretrained(name).to(device).eval()
    text = proc.tokenizer(list(OWL_PROMPTS), padding="max_length", return_tensors="pt").to(device)
    amp = torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda"))
    t0, done = time.time(), 0
    for c0 in range(0, len(todo), chunk):
        ps = todo[c0:c0 + chunk]
        dl = DataLoader(Images(root, ps, proc.image_processor), batch_size=batch, num_workers=workers,
                        pin_memory=device.startswith("cuda"))
        rows, j = [], 0
        with torch.no_grad():
            for px, sizes in dl:
                n = len(px)
                with amp:
                    o = model(input_ids=text.input_ids.repeat(n, 1), attention_mask=text.attention_mask.repeat(n, 1),
                              pixel_values=px.to(device))
                for b, sc, lab in boxes_for(o.logits, o.pred_boxes, sizes, min_score, 0.5, 20):
                    k = int(np.argmax(sc)) if len(sc) else -1
                    rows.append({"path": ps[j], "owl_max": float(sc[k]) if k >= 0 else 0.0,
                                 "owl_prompt": OWL_PROMPTS[int(lab[k])] if k >= 0 else "",
                                 "owl_n02": int((sc >= 0.2).sum()), "owl_n03": int((sc >= 0.3).sum()),
                                 **{c: float(b[k, i]) if k >= 0 else np.nan for i, c in enumerate(("x0", "y0", "x1", "y1"))}})
                    j += 1
        dst = out / f"part-{int(time.time() * 1000)}-{os.getpid()}.parquet"
        pd.DataFrame(rows).to_parquet(dst.with_suffix(".tmp"), index=False)
        dst.with_suffix(".tmp").rename(dst)
        done += len(ps)
        log(f"  OWL {done:,}/{len(todo):,} ({done / (time.time() - t0):.1f} img/s)")
    return done


def owl_screened(root: Path) -> pd.DataFrame:
    fs = sorted((root / V2_OPS / "owl").glob("part-*.parquet"))
    if not fs:
        return pd.DataFrame(columns=["path", "owl_max", "owl_prompt", "owl_n02", "owl_n03", "x0", "y0", "x1", "y1"])
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).drop_duplicates("path", keep="last")


def v2_manifest(old: pd.DataFrame, sel: pd.DataFrame, aud: pd.DataFrame, on_disk: np.ndarray, rule: dict,
                presence_thr: float, owl: pd.DataFrame | None = None) -> pd.DataFrame:
    """negatives_v2: every old row unchanged (new columns: hard False, tier 'd044'), then the selected frames that are
    on disk and audited. Firing frames (presence >= presence_thr or a box >= BOX_FIRE) are hard=True when the rule
    keeps them; with rule['keep_firing'] False, those at presence >= rule['cut_presence'] or a box >=
    rule['cut_box'] become kind 'plant_suspect' (no consumer reads it). With an OWLv2 screen (owl: path, owl_max) and
    rule['owl_cut'], new frames whose best plant-prompt box reaches owl_cut are plant_suspect too; owl_max is
    reported for every screened row, old ones included (their kind is never changed)."""
    new = sel[on_disk].merge(aud[["path", "presence", "box_max", "n_fire_boxes"]], on="path", how="inner")
    fire = (new.presence >= presence_thr) | (new.box_max >= BOX_FIRE)
    if rule.get("keep_firing", True):
        drop = np.zeros(len(new), bool)
    else:
        drop = fire & ((new.presence >= rule.get("cut_presence", np.inf)) | (new.box_max >= rule.get("cut_box", np.inf)))
    owl_of = owl.drop_duplicates("path", keep="last").set_index("path").owl_max if owl is not None and len(owl) else None
    new_owl = new.path.map(owl_of).to_numpy(float) if owl_of is not None else np.full(len(new), np.nan)
    if "owl_cut" in rule:
        drop = drop | (new_owl >= rule["owl_cut"])
    new = new.assign(kind=np.where(drop, "plant_suspect", "plant_free"), hard=(fire & ~drop).to_numpy(), owl_max=new_owl)
    cols = list(old.columns)
    o = old.assign(hard=False, tier="d044", oi_split=None, oi_labels=None, presence_int8=np.nan, box_max_int8=np.nan,
                   owl_max=old.path.map(owl_of).to_numpy(float) if owl_of is not None else np.nan)
    n = new.rename(columns={"presence": "presence_int8", "box_max": "box_max_int8"})
    extra = ["hard", "tier", "oi_split", "oi_labels", "presence_int8", "box_max_int8", "owl_max"]
    v2 = pd.concat([o[cols + extra], n[cols + extra]], ignore_index=True)
    v2["hard"] = v2.hard.astype(bool)
    return v2


def share_report(v2: pd.DataFrame, plant_totals=(2_100_000, 2_400_000)) -> str:
    pf = v2[(v2.kind == "plant_free")]
    lines = [v2.groupby(["source", "kind", "split"]).size().unstack(fill_value=0).to_string(),
             f"plant_free by split: {pf.split.value_counts().to_dict()}; hard {int(pf.hard.sum()):,}"]
    tr = int((pf.split == "train").sum())
    for p in plant_totals:
        lines.append(f"  with {p:,} plant training images: plant_free train {tr:,} = {tr / (tr + p):.1%} of the image pool")
    return "\n".join(lines)


def v2_write(root: Path, rule_path: Path | None = None, log=print) -> pd.DataFrame:
    sel = pd.read_parquet(root / V2_OPS / "selection.parquet")
    old = pd.read_parquet(root / "manifests/negatives.parquet")
    rule_path = rule_path or root / V2_OPS / "rule.json"
    rule = json.loads(rule_path.read_text()) if rule_path.exists() else {"keep_firing": True, "note": "no rule.json yet"}
    on_disk = np.array([(root / p).exists() for p in sel.path])
    aud = audited(root)
    owl = owl_screened(root)
    v2 = v2_manifest(old, sel, aud, on_disk, rule, presence_boxes(root), owl if len(owl) else None)
    assert v2.iloc[:len(old)][list(old.columns)].reset_index(drop=True).equals(old), "old rows changed"
    out = root / "manifests/negatives_v2.parquet"
    tmp = out.with_suffix(".tmp.parquet")
    v2.to_parquet(tmp, index=False)
    tmp.replace(out)
    log(f"rule {rule}; selected {len(sel):,}, on disk {int(on_disk.sum()):,}, audited {len(aud):,}, OWL {len(owl):,}; "
        f"wrote {out}: {len(v2):,} rows ({len(v2) - len(old):,} new)")
    log(share_report(v2))
    return v2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-openimages", type=int, default=0, help="Open Images photos per kind to select and download")
    ap.add_argument("--vg", action="store_true", help="only apply the Visual Genome audit to the existing manifest")
    v2 = ap.add_argument_group("v2 (2026-11-30): new files only; negatives.parquet is never written by these")
    v2.add_argument("--v2-select", type=int, default=0, help="select N new Open Images plant_free photos")
    v2.add_argument("--v2-seed", type=int, default=52)
    v2.add_argument("--v2-more", type=int, default=0, help="select N more photos (a new part), none already selected")
    v2.add_argument("--part", type=int, default=None, help="--v2-fetch / --v2-audit: only this selection part")
    v2.add_argument("--v2-fetch", action="store_true", help="download the selection (resumable); touches ops/negv2/fetch.done")
    v2.add_argument("--v2-workers", type=int, default=16, help="concurrent downloads (<= 16: shared home connection)")
    v2.add_argument("--v2-audit", action="store_true", help="INT8 detector over the downloaded frames (export venv)")
    v2.add_argument("--follow", action="store_true", help="--v2-audit: keep scoring new files until fetch.done")
    v2.add_argument("--limit", type=int, default=None, help="--v2-audit: score at most this many frames this run")
    v2.add_argument("--threads", type=int, default=4, help="--v2-audit: LiteRT CPU threads")
    v2.add_argument("--detector", default=V2_DETECTOR, help="--v2-audit: INT8 app graph, relative to TRANSFERNER_DATA")
    v2.add_argument("--v2-sheets", choices=["firing", "quiet"], help="contact sheets of firing / non-firing audited frames")
    v2.add_argument("--n", type=int, default=100, help="--v2-sheets: frames per sheet set")
    v2.add_argument("--tier", default=None, help="--v2-sheets: only this tier")
    v2.add_argument("--v2-write", action="store_true", help="write manifests/negatives_v2.parquet (ops/negv2/rule.json)")
    v2.add_argument("--v2-owl", action="store_true", help="GPU: OWLv2 plant screen of the v2 frames (queue it; not beside training)")
    v2.add_argument("--with-old", action="store_true", help="--v2-owl: also the D-044 Open Images plant_free frames")
    v2.add_argument("--device", default="cuda", help="--v2-owl device (cpu for a smoke test with --limit)")
    v2.add_argument("--batch", type=int, default=16, help="--v2-owl batch")
    args = ap.parse_args()
    root = data_root()
    out = root / "manifests/negatives.parquet"
    if args.v2_select or args.v2_more or args.v2_fetch or args.v2_audit or args.v2_sheets or args.v2_write or args.v2_owl:
        say = lambda s: print(s, flush=True)
        if args.v2_select:
            v2_select(root, args.v2_select, args.v2_seed, log=say)
        if args.v2_more:
            prev = pd.read_parquet(root / V2_OPS / "selection.parquet")
            part = int(prev.get("part", pd.Series([1])).max()) + 1
            v2_select(root, args.v2_more, args.v2_seed + part - 1, exclude=set(prev.image_id), part=part, log=say)
        sel = pd.read_parquet(root / V2_OPS / "selection.parquet")
        done_flag = root / V2_OPS / ("fetch.done" if args.part is None else f"fetch{args.part}.done")
        if args.part is not None:
            sel = sel[sel.get("part", 1) == args.part].reset_index(drop=True)
        if args.v2_fetch:
            assert 1 <= args.v2_workers <= 16, "at most 16 concurrent downloads"
            ok = fetch(root, sel, workers=args.v2_workers)
            print(f"open images v2: {ok:,} of {len(sel):,} on disk", flush=True)
            done_flag.write_text(f"{ok} {len(sel)} {time.strftime('%F %T')}\n")
        if args.v2_audit:
            v2_audit(root, sel, root / args.detector, args.threads, follow=args.follow,
                     done_flag=done_flag, limit=args.limit, log=say)
        if args.v2_sheets:
            a = audited(root).merge(sel[["path", "image_id", "tier"]], on="path")
            if args.tier:
                a = a[a.tier == args.tier]
            a = a[a.fire] if args.v2_sheets == "firing" else a[~a.fire]
            a = a.sample(min(args.n, len(a)), random_state=args.v2_seed).reset_index(drop=True)
            tag = f"{args.v2_sheets}{'_' + args.tier if args.tier else ''}"
            a.to_csv(root / V2_OPS / f"sheets_{tag}.csv", index_label="k")
            ps = contact_sheets(root, a, root / V2_OPS / "sheets", tag)
            print(f"{len(a)} frames on {len(ps)} sheets: {ps[0].parent}/{tag}_*.jpg; list {root / V2_OPS / f'sheets_{tag}.csv'}")
        if args.v2_owl:
            paths = list(sel.path)
            if args.with_old:
                old = pd.read_parquet(out)
                paths += list(old[(old.source == "openimages") & (old.kind == "plant_free")].path)
            paths = paths[:args.limit] if args.limit else paths
            v2_owl(root, paths, args.device, args.batch, threads=args.threads, log=say)
        if args.v2_write:
            v2_write(root, log=say)
        return
    if args.vg:
        m = vg_audit(root, pd.read_parquet(out))
        m.to_parquet(out, index=False)
        print(m.groupby(["source", "kind", "split"]).size().unstack(fill_value=0).to_string())
        return
    parts = [coco(root), places(root)]
    print(f"coco: {len(parts[0]):,} ({parts[0].kind.value_counts().to_dict()}); places365 vegetation: {len(parts[1]):,}", flush=True)
    if args.fetch_openimages:
        oi = openimages_select(root, args.fetch_openimages)
        ok = fetch(root, oi)
        oi = oi[[(root / p).exists() for p in oi.path]]
        print(f"open images: {ok:,} fetched, {len(oi):,} on disk", flush=True)
        parts.append(oi)
    m = vg_audit(root, pd.concat(parts, ignore_index=True))
    m.to_parquet(out, index=False)
    print(m.groupby(["source", "kind", "split"]).size().unstack(fill_value=0).to_string())
    print(f"wrote {out}: {len(m):,} frames")


if __name__ == "__main__":
    main()
