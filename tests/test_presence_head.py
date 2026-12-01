"""D-053 plant-presence logit (train_live_head --presence-head) on synthetic inputs (CPU, no data): without it the
model's outputs are today's; with it the whole-frame genus logits are unchanged (same weights, eval mode) and one
presence logit per photo is added; the step's targets mark plant-free frames 0 in both streams."""
import torch

from transferner.train.train_detector import build
from transferner.train.train_live_head import IMG_NEG_LABEL, presence_targets
from transferner.utils.config import load


def _models():
    torch.manual_seed(0)
    bb = load("detector")["model"]["backbone"]
    a = build(12, bb, 224, pretrained=False, head="shared", image_aux=True, image_head=64, min_ratio=0.1).eval()
    b = build(12, bb, 224, pretrained=False, head="shared", image_aux=True, image_head=64, min_ratio=0.1, presence=True).eval()
    missing, unexpected = b.load_state_dict(a.state_dict(), strict=False)
    assert not unexpected and sorted(missing) == ["head.presence.bias", "head.presence.weight"]
    return a, b


def test_presence_head_keeps_the_genus_outputs():
    from transferner.train.train_detector import Net
    a, b = _models()
    x = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        oa, ob = Net(a)(x), Net(b)(x)
    assert "presence_logit" not in oa and ob["presence_logit"].shape == (3,)
    for k in ("image_logits", "cls_logits", "bbox_regression"):
        assert torch.equal(oa[k], ob[k]), k
    assert torch.equal(b.head.image_logits(list(b.backbone(x).values())), ob["image_logits"])


def test_presence_targets():
    t = presence_targets(torch.tensor([False, True, False]), 3, torch.tensor([4, IMG_NEG_LABEL]))
    assert t.tolist() == [1.0, 0.0, 1.0, 1.0, 0.0]
    assert presence_targets(None, 2, torch.tensor([IMG_NEG_LABEL])).tolist() == [1.0, 1.0, 0.0]


def test_presence_loss_backprops_into_the_head_only_through_its_inputs():
    _, b = _models()
    b.train()
    from transferner.train.train_detector import Net
    out = Net(b)(torch.randn(2, 3, 224, 224))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out["presence_logit"], torch.tensor([1.0, 0.0]))
    loss.backward()
    assert b.head.presence.weight.grad is not None and b.head.image_cls[1].weight.grad is not None
    assert b.head.image_cls[5].weight.grad is None                 # the genus classifier is not on its path
