"""Run the original FM4Foot detector on roof polygon prompts."""

import argparse
import inspect
import json
import sys
from collections import defaultdict
from pathlib import Path

import mmcv
import numpy as np
import torch
from pycocotools import mask as coco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmdet.models import build_detector  # noqa: E402


def fuse(delta, absolute, flags, i):
    for j, scores in enumerate(flags):
        if scores[i] < 0.5:
            if j == 0:
                return absolute[0][i], 1
            moved = sum(step[i] for step in delta[:j])
            return (sum(step[i] for step in absolute[: j + 1]) - moved) / (j + 2), j + 1
    return np.mean([step[i] for step in absolute], axis=0), len(flags)


def prompts(rows, size, device):
    masks, boxes = [], []
    for row in rows:
        rings = row["roof_mask"]
        if not isinstance(rings[0], list):
            rings = [rings]
        rle = coco.merge(coco.frPyObjects(rings, size, size))
        mask = mmcv.imresize(coco.decode(rle), (1024, 1024), interpolation="nearest")
        masks.append(mask[::4, ::4])
        x, y, w, h = coco.toBbox(rle)
        boxes.append([x, y, x + w, y + h])
    boxes = torch.tensor(boxes, dtype=torch.float32, device=device) * (1024 / size)
    masks = torch.tensor(np.stack(masks), dtype=torch.float32, device=device)
    return [boxes[None]], [masks[None, :, None]]


@torch.no_grad()
def predict(args):
    cfg = mmcv.Config.fromfile(args.config)
    model = build_detector(cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg)
    opts = (
        {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    )
    obj = torch.load(args.checkpoint, map_location="cpu", **opts)
    state = {
        k[7:] if k.startswith("module.") else k: v for k, v in obj.get("state_dict", obj).items()
    }
    for key in ("pixel_mean", "pixel_std"):
        if key not in model.state_dict():
            state.pop(key, None)
    model.load_state_dict(state, strict=True)
    del obj, state
    model.to(args.device).eval()
    norm = cfg.img_norm_cfg
    data = json.loads(args.annotations.read_bytes())
    groups = defaultdict(list)
    for row in data["annotations"]:
        groups[row["image_id"]].append(row)
    for info in data["images"]:
        rows = groups.pop(info["id"], [])
        if not rows:
            continue
        image = mmcv.imread(str(args.images / info["file_name"]))
        h, w = image.shape[:2]
        if h != w or (h, w) != (info["height"], info["width"]):
            raise ValueError("Expected square image matching metadata: " + info["file_name"])
        meta = dict(ori_shape=image.shape, img_shape=(1024, 1024, 3), scale_factor=[1024 / w] * 4)
        image = mmcv.imnormalize(
            mmcv.imresize(image, (1024, 1024)), np.array(norm.mean), np.array(norm.std), norm.to_rgb
        )
        x = torch.from_numpy(image.transpose(2, 0, 1).copy()).to(args.device)
        for start in range(0, len(rows), args.chunk):
            batch = rows[start : start + args.chunk]
            boxes, masks = prompts(batch, w, args.device)
            _, _, delta, absolute, flags = model.forward_test(
                [x[None]], [[meta]], gt_bboxes=boxes, gt_masks=masks
            )
            for series in (delta, absolute, flags):
                if not len(series) or any(len(step) != len(batch) for step in series):
                    raise RuntimeError(f"Prompt count mismatch for image {info['id']}")
            for i, row in enumerate(batch):
                offset, steps = fuse(delta, absolute, flags, i)
                yield dict(id=row["id"], image_id=info["id"], offset=offset.tolist(), steps=steps)
    if groups:
        raise ValueError("Missing image metadata for annotation(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("checkpoint", help="Trusted local FM4Foot checkpoint")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.chunk <= 100:
        parser.error("--chunk must be between 1 and 100")
    with torch.no_grad():
        output = list(predict(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(annotations=output), allow_nan=False), encoding="utf8")
    print("Predictions:", len(output))


if __name__ == "__main__":
    main()
