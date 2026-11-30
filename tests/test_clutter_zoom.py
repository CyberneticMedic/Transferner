"""D-051 ClutterZoomOut: the zoomed-out photo is pasted, feathered, onto a vegetation scene and its boxes move with it."""
import torch
from torchvision.io import write_png

from transferner.train.train_live_head import ClutterZoomOut


def test_clutter_zoom_moves_boxes_with_the_photo(tmp_path):
    torch.manual_seed(0)
    bg = torch.full((3, 200, 300), 30, dtype=torch.uint8)
    write_png(bg, str(tmp_path / "veg.png"))
    img = torch.zeros((3, 60, 80), dtype=torch.uint8)
    img[:, 20:40, 30:50] = 255                                   # a bright "plant" at x 30-50, y 20-40
    px = torch.tensor([[30.0, 20.0, 50.0, 40.0]])
    z = ClutterZoomOut(tmp_path, ["veg.png"], p=1.0, side=(2.0, 2.0))
    out, moved = z(img, px)
    assert out.shape == (3, 120, 160)
    x0, y0, x1, y1 = moved[0].round().int().tolist()
    assert (x1 - x0, y1 - y0) == (20, 20)
    assert out[:, y0 + 2:y1 - 2, x0 + 2:x1 - 2].min() == 255    # the plant is where its box says, inside the feather
    ox, oy = x0 - 30, y0 - 20                                    # the photo's offset on the canvas
    assert 0 <= ox <= 80 and 0 <= oy <= 60
    outside = torch.ones(120, 160, dtype=torch.bool)
    outside[oy:oy + 60, ox:ox + 80] = False
    assert out[:, outside].float().mean() == 30                  # the rest of the canvas is the vegetation scene


def test_clutter_zoom_skips_with_probability_or_no_scenes(tmp_path):
    img = torch.zeros((3, 10, 10), dtype=torch.uint8)
    px = torch.tensor([[1.0, 1.0, 5.0, 5.0]])
    out, b = ClutterZoomOut(tmp_path, [], p=1.0)(img, px)
    assert out is img and torch.equal(b, px)
    out, b = ClutterZoomOut(tmp_path, ["x.png"], p=0.0)(img, px)
    assert out is img and torch.equal(b, px)
