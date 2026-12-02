"""D-053 --clean-split helpers (train_live_head) on synthetic manifests (CPU, no data): the box manifest's held-out
photos and observations, dropping rows by photo or observation, the regional pool without the box manifest's train,
and candid photos without held-out observations."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from transferner.train.train_live_head import box_split_observations, candid_items, drop_held, regional_pool


def _root(root: Path):
    (root / "manifests").mkdir()
    (root / "emb").mkdir()
    pd.DataFrame({"uuid": ["a1", "a2", "b1", "c1", "d1", "e1"],
                  "observation_id": ["A", "A", "B", "C", "D", None],
                  "path": [f"raw/{u}.jpg" for u in ["a1", "a2", "b1", "c1", "d1", "e1"]]}).to_parquet(root / "manifests/images.parquet")
    pd.DataFrame({"uuid": ["a1", "a1", "b1", "c1", "e1"], "split": ["val", "val", "train", "test", "val"]}).to_parquet(
        root / "manifests/boxes.parquet")
    pd.DataFrame({"class_idx": [0], "genus": ["Acer"]}).to_parquet(root / "manifests/species.parquet")
    pd.DataFrame({"uuid": ["a2", "b1", "d1", "e1"], "class_idx": 0, "is_specimen": False,
                  "source": "gbif_regional"}).to_parquet(root / "emb/val.parquet")


def test_box_split_observations_and_drop_held():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        _root(root)
        u, o = box_split_observations(root, "manifests/boxes.parquet", ("val", "test"))
        assert u == {"a1", "c1", "e1"} and o == {"A", "C"}                  # e1 has no observation id
        m = pd.DataFrame({"uuid": ["a1", "a2", "b1", "d1", "e1", "zz"]})
        assert drop_held(m, root, (u, o)).uuid.tolist() == ["b1", "d1", "zz"]   # a2 shares a1's observation
        assert drop_held(m, root, None) is m


def test_regional_pool_without_box_train():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        _root(root)
        held = box_split_observations(root, "manifests/boxes.parquet", ("train",))
        assert [it[0] for it in regional_pool(root, "val", {"Acer": 0}, emb="emb")] == [
            "raw/a2.jpg", "raw/b1.jpg", "raw/d1.jpg", "raw/e1.jpg"]
        pool = regional_pool(root, "val", {"Acer": 0}, emb="emb", held=held)
        assert [it[0] for it in pool] == ["raw/a2.jpg", "raw/d1.jpg", "raw/e1.jpg"] and pool[0][2].tolist() == [1]


def test_candid_items_without_held_observations():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / "manifests").mkdir()
        rows = [("c1", "train", "Acer", "a tree", 0.1, 0.1, 0.5, 0.9), ("c2", "train", "Acer", "a shrub", 0, 0.5, 0.2, 0.7),
                ("c3", "train", "Acer", "a tree", 0.2, 0.2, 0.6, 0.6)]
        df = pd.DataFrame(rows, columns=["uuid", "split", "genus", "prompt", "x0", "y0", "x1", "y1"])
        df["fallback"] = False
        df["path"] = "raw/candid/" + df.uuid + ".jpg"
        df.to_parquet(root / "manifests/boxes_candid.parquet")
        pd.DataFrame({"uuid": ["c1", "c2", "c3"], "observation_id": ["X", "Y", None]}).to_parquet(
            root / "manifests/candid_photos.parquet")
        items, _ = candid_items(root, ["Acer"], held_obs={"Y"})
        assert [it[0] for it in items] == ["raw/candid/c1.jpg", "raw/candid/c3.jpg"]
        items, _ = candid_items(root, ["Acer"])
        assert len(items) == 3 and np.allclose(items[0][1], [[0.1, 0.1, 0.5, 0.9]])
