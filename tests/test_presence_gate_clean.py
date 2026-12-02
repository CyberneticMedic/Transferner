"""D-053: presence_gate.clean_free marks the v1 plant-free frames that negatives v2 still holds plant_free (CPU, no data)."""
import tempfile
from pathlib import Path

import pandas as pd

from transferner.eval.presence_gate import clean_free


def test_clean_free_follows_the_v2_kind():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        assert clean_free(root, ["a.jpg"]) is None                                 # no v2 manifest
        (root / "manifests").mkdir()
        pd.DataFrame({"path": ["coco.jpg", "oi_plant.jpg", "oi_free.jpg"],
                      "kind": ["plant_free", "plant_suspect", "plant_free"]}).to_parquet(root / "manifests/negatives_v2.parquet")
        assert clean_free(root, ["coco.jpg", "oi_plant.jpg", "oi_free.jpg", "gone.jpg"]).tolist() == [True, False, True, False]
