"""D-053 --real-zoom-out: LiveBoxSet's real-photo stream zooms out through its real_zoom hook (CPU, no data):
without the hook the stream is as before, and with it the targets shrink with the photo, the whole-plant flags follow
them and the canvas is the plant-free frame."""
import tempfile
from pathlib import Path

import torch
from torchvision.io import write_png

from test_part_negatives import S, _items, _photos, _whole_of
from transferner.train.train_live_head import ClutterZoomOut, LiveBoxSet


def _kw(root, items, paths):
    return dict(root=root, items=items, size=S, low_light_p=0.0, photo="jitter", wb_p=0.0, p_comp=0.25, p_neg=0.0,
                negs=[], vegs=paths, fallback_off=set(), comp_items=items)


def test_real_stream_unchanged_without_the_hook():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        paths = _photos(root)
        items = _items(paths)
        kw = {**_kw(root, items, paths), "p_comp": 0.0}     # real-photo stream only (r >= p_comp always)
        a_ds, b_ds = LiveBoxSet(**kw), LiveBoxSet(**kw, real_zoom=None)
        for s in range(4):
            torch.manual_seed(s)
            a = a_ds[s % len(items)]
            torch.manual_seed(s)
            b = b_ds[s % len(items)]
            assert all(torch.equal(x, y) for x, y in zip(a[:3], b[:3]))


def test_real_stream_zooms_out_onto_the_canvas():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        paths = _photos(root)
        items = _items(paths)
        write_png(torch.full((3, 300, 400), 7, dtype=torch.uint8), str(root / "free.png"))
        kw = {**_kw(root, items, paths), "p_comp": 0.0}
        base = LiveBoxSet(**kw, whole=_whole_of(items))
        zoom = LiveBoxSet(**kw, whole=_whole_of(items), real_zoom=ClutterZoomOut(root, ["free.png"], p=1.0, side=(3.0, 3.0)))
        area = lambda b: float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).sum())
        shrunk = 0
        for s in range(8):
            torch.manual_seed(s)
            img_a, b_a, l_a, _, (_, _, wh_a) = base[0]
            torch.manual_seed(s)
            img_z, b_z, l_z, _, (_, _, wh_z) = zoom[0]
            assert len(wh_z) in (0, len(b_z))
            if len(b_z) and len(b_a):
                shrunk += area(b_z) < area(b_a)
        assert shrunk >= 4                                        # a 3x zoom-out shrinks the targets on most draws
        torch.manual_seed(0)
        z = ClutterZoomOut(root, ["free.png"], p=1.0, side=(3.0, 3.0))
        img = torch.full((3, 50, 60), 200, dtype=torch.uint8)
        out, px = z(img, torch.tensor([[10.0, 10.0, 20.0, 20.0]]))
        assert out.shape == (3, 150, 180) and (out == 7).float().mean() > 0.8   # mostly the plant-free canvas
