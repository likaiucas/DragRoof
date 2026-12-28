"""ObliCity polygons, normalized inputs, and continuous training states."""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def polygons(values):
    if not values:
        raise ValueError("Missing polygon")
    rings = values if isinstance(values[0], list) else [values]
    result = []
    for ring in rings:
        a = np.asarray(ring, dtype=np.float32).reshape(-1, 2)
        if len(a) < 3 or not np.isfinite(a).all():
            raise ValueError("Expected at least three finite vertices")
        result.append(a)
    return result


def read_data(path):
    obj = json.loads(Path(path).read_bytes())
    images = {im["id"]: im for im in obj["images"]}
    groups = defaultdict(list)
    seen = set()
    for ann in obj["annotations"]:
        if ann["id"] in seen or ann["image_id"] not in images:
            raise ValueError("Duplicate annotation ID or unknown image")
        seen.add(ann["id"])
        groups[ann["image_id"]].append(ann)
    return [(images[i], rows) for i, rows in groups.items()]


def raster(rings, size):
    mask = Image.new("L", (size, size))
    draw = ImageDraw.Draw(mask)
    for ring in rings:
        draw.polygon(ring.flatten().tolist(), fill=1)
    return torch.from_numpy(np.array(mask, dtype=np.uint8)).float()


def prepare(image, rows, size, train=False, flip=False):
    w, h = image.size
    ratio = size / max(w, h)
    width, height = max(1, round(ratio * w)), max(1, round(ratio * h))
    scale = np.array([width / w, height / h], dtype=np.float32)
    rgb = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    pixels = torch.tensor(np.asarray(rgb), dtype=torch.float32).permute(2, 0, 1)
    mean = pixels.new_tensor([123.675, 116.28, 103.53])[:, None, None]
    std = pixels.new_tensor([58.395, 57.12, 57.375])[:, None, None]
    x = torch.zeros((1, 3, size, size))
    x[0, :, :height, :width] = (pixels - mean) / std
    masks = []
    labels = []
    vectors = []
    flags = []
    t = random.random() if train else 0.0
    for ann in rows:
        roof = polygons(ann["roof_mask"])

        def render(poly):
            return raster([r * scale / 4 for r in poly], size // 4)

        if not train:
            masks.append(render(roof))
            continue
        v = np.array(ann["offset"], dtype=np.float32)
        if v.shape != (2,) or not np.isfinite(v).all():
            raise ValueError("Expected a finite two-component RFOV")
        foot = (
            polygons(ann["footprint_mask"]) if ann.get("footprint_mask") else [a - v for a in roof]
        )
        state = [a + t * v for a in foot]
        current = render(state)
        masks.append(current)
        building = polygons(ann["building_mask"]) if ann.get("building_mask") else roof + foot
        labels.append(torch.stack([render(roof), render(building), render(foot), current]))
        vectors.append(torch.tensor(v * scale))
        flags.append(float(np.linalg.norm(t * v) > 10))
    if not rows:
        return x, torch.empty((0, 1, size // 4, size // 4)), scale
    prompt = torch.stack(masks)[:, None]
    if not train:
        return x, prompt, scale
    y = torch.stack(labels)
    offsets = torch.stack(vectors)
    if flip:
        # Apply the same reflection to the image, supervision and vector field.
        axis = random.choice([-1, -2])
        x, prompt, y = [a.flip(axis) for a in (x, prompt, y)]
        offsets[:, 0 if axis == -1 else 1] *= -1
    return x, prompt, offsets, -t * offsets, torch.tensor(flags), y


def image_path(root, im):
    root = Path(root).resolve()
    path = (root / im["file_name"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image must be inside the specified root")
    return path
