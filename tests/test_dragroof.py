import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from dragroof.data import image_path, prepare, read_data
from dragroof.inference import evaluate
from dragroof.model import DragRoof, fuse, load_model, shift
from dragroof.train import losses

demo = Path(__file__).resolve().parents[1] / "demo"


def test_stop_first_last_and_fallback():
    g = torch.tensor([[[6.0, 0], [4.0, 0], [2.0, 0]]] * 4)
    r = torch.tensor([[[-3.0, 0], [-2.0, 0], [-10.0, 0]]] * 4)
    s = torch.tensor([[0.6, 0.2, 0.7], [0.5, 0.6, 0.4], [0.5, 0.1, 0.9], [0.1, 0.2, 0.5]])
    pred, k = fuse(g, r, s)
    assert k.tolist() == [1, 2, 3, 3]
    torch.testing.assert_close(pred[:, 0], torch.tensor([6.0, 13 / 3, 17 / 4, 4.0]))


def test_shift_no_wrap():
    m = torch.zeros(1, 1, 8, 8)
    m[0, 0, 4, 3] = 1
    assert shift(m, torch.tensor([[2.0, -1.0]])).nonzero().tolist() == [[0, 0, 3, 5]]
    assert not shift(m, torch.tensor([[6.0, 0.0]])).any()


def test_id_integrity_and_strict_bins(tmp_path):
    gt = dict(
        images=[dict(id=1)],
        annotations=[
            dict(id=i, image_id=1, offset=[v, 0]) for i, v in enumerate([0, 10, 11, 100, 101, 7])
        ],
    )
    p = tmp_path / "ref.json"
    p.write_text(json.dumps(gt))
    q = tmp_path / "pred.json"
    a = gt["annotations"][:-1]
    q.write_text(json.dumps(dict(annotations=a[::-1])))
    result = evaluate(p, q)
    assert result["missing"] == 1 and result["aEPE"] == 0
    assert result["bin_counts"] == [0, 1] + [0] * 8 + [1]
    assert result["mEPE"] is None
    q.write_text(json.dumps(dict(annotations=a + [a[0]])))
    with pytest.raises(ValueError):
        evaluate(p, q)


def test_directed_metrics(tmp_path):
    p = tmp_path / "ref.json"
    q = tmp_path / "pred.json"
    for f, v in [(p, [3, 0]), (q, [0, 4])]:
        f.write_text(
            json.dumps(dict(images=[dict(id=0)], annotations=[dict(image_id=0, id=8, offset=v)]))
        )
    res = evaluate(p, q)
    assert res["aLE"] == 1 and res["aEPE"] == 5 and res["aAE"] == pytest.approx(1.570796)


def test_shape_and_no_gt_leakage():
    im, anns = read_data(demo / "example.json")[0]
    image = Image.open(image_path(demo, im))
    x, m, _ = prepare(image, anns, 64)
    _, other, _ = prepare(image, [dict(roof_mask=a["roof_mask"]) for a in anns], 64)
    assert torch.equal(m, other)
    model = DragRoof(tiny=True).eval()
    a, k = model.predict(x, m, steps=3, chunk=1)
    b, j = model.predict(x, m, steps=3, chunk=3)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    assert torch.equal(k, j)
    assert model.predict(x, m[:0])[0].shape == (0, 2)


def test_training_and_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr("random.random", lambda: 0.5)
    im, anns = read_data(demo / "example.json")[0]
    x, p, *target = prepare(Image.open(image_path(demo, im)), anns, 64, train=True)
    assert torch.equal(target[0] * -0.5, target[1])
    model = DragRoof(tiny=True)
    total = sum(losses(model(x, p), *target).values())
    total.backward()
    for layer in (
        model.mask_decoder.fc_offset,
        model.mask_decoder.osm2foot_fc,
        model.mask_decoder.end_token_fc_out,
    ):
        assert torch.isfinite(layer.weight.grad).all()
    state = tmp_path / "model.pth"
    torch.save(
        dict(tiny=True, state_dict={"module." + k: v for k, v in model.state_dict().items()}), state
    )
    other = load_model(state)
    torch.testing.assert_close(model(x, p)[0], other(x, p)[0])


def test_checkpoint_rejects_incomplete_weights(tmp_path):
    p = tmp_path / "bad.pth"
    torch.save(dict(tiny=True, state_dict={}), p)
    with pytest.raises(RuntimeError):
        load_model(p)


def test_no_path_escape(tmp_path):
    with pytest.raises(ValueError):
        image_path(tmp_path, dict(file_name="../file.png"))
