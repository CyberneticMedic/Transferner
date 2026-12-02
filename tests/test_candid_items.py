"""train_live_head.candid_items (D-053 --candid) on a synthetic candid manifest (CPU, no data): train rows only, the
checkpoint's genera only, drop_nested as the trainer loads boxes, labels genus index + 1, whole flags from the
prompts, and ignore boxes keyed by the photo's path."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from transferner.train.train_live_head import candid_items


def _write(root: Path):
    (root / "manifests").mkdir()
    rows = [  # uuid, split, genus, prompt, x0, y0, x1, y1
        ("c1", "train", "Acer", "a tree", 0.1, 0.1, 0.5, 0.9),
        ("c1", "train", "Acer", "a leaf", 0.2, 0.2, 0.3, 0.3),        # 100% inside the tree: drop_nested removes it
        ("c1", "train", "Acer", "a leaf", 0.6, 0.6, 0.7, 0.7),        # beside it: kept, a part
        ("c2", "train", "Rubus", "a shrub", 0.0, 0.5, 0.2, 0.7),
        ("c3", "train", "Zzz", "a plant", 0.1, 0.1, 0.2, 0.2),        # genus not in the checkpoint: out
        ("c4", "val", "Acer", "a tree", 0.1, 0.1, 0.4, 0.4),          # val: out
    ]
    df = pd.DataFrame(rows, columns=["uuid", "split", "genus", "prompt", "x0", "y0", "x1", "y1"])
    df["fallback"] = False
    df["path"] = "raw/candid/" + df.uuid + ".jpg"
    df.to_parquet(root / "manifests/boxes_candid.parquet")
    pd.DataFrame([("c1", "train", "Acer", "a shrub", 0.8, 0.0, 1.0, 0.2), ("c4", "val", "Acer", "a shrub", 0, 0, 0.1, 0.1)],
                 columns=["uuid", "split", "genus", "prompt", "x0", "y0", "x1", "y1"]).to_parquet(root / "manifests/boxes_candid_ignore.parquet")


def test_candid_items():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        _write(root)
        whole = {}
        items, ign = candid_items(root, ["Acer", "Rubus"], whole=whole)
        assert [it[0] for it in items] == ["raw/candid/c1.jpg", "raw/candid/c2.jpg"]
        p, xy, lab = items[0]
        assert xy.dtype == np.float32 and len(xy) == 2 and lab.tolist() == [1, 1]          # the nested leaf is gone
        assert items[1][2].tolist() == [2]
        assert whole["raw/candid/c1.jpg"].tolist() == [True, False] and whole["raw/candid/c2.jpg"].tolist() == [True]
        assert list(ign) == ["raw/candid/c1.jpg"] and np.allclose(ign["raw/candid/c1.jpg"], [[0.8, 0.0, 1.0, 0.2]])
        items2, _ = candid_items(root, ["Rubus"])
        assert [it[2].tolist() for it in items2] == [[1]]                                   # labels follow the genera list


def test_candid_items_part_flags():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        _write(root)
        part = {}
        candid_items(root, ["Acer", "Rubus"], part=part, part_prompts=("a leaf", "a wildflower"))
        assert part["raw/candid/c1.jpg"].tolist() == [False, True] and part["raw/candid/c2.jpg"].tolist() == [False]
