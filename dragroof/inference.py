"""Output one record per prompt with the original annotation ID."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import image_path, polygons, prepare, read_data
from .model import load_model


def overlay(image, rows, preds):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    for row, pred in zip(rows, preds):
        for poly in polygons(row["roof_mask"]):
            q = poly - np.asarray(pred["offset"])
            for ring, color in [(poly, "#ffb52e"), (q, "#20e6da")]:
                draw.line(np.vstack([ring, ring[0]]).flatten().tolist(), fill=color, width=3)
            draw.line([*poly.mean(0), *q.mean(0)], fill="white", width=2)
    return image


def predict(args):
    model = load_model(args.weights, args.device)
    output = []
    for im, rows in read_data(args.annotations):
        with Image.open(image_path(args.images, im)) as image:
            x, p, scale = prepare(image, rows, model.size)
            xy, k = model.predict(
                x.to(args.device),
                p.to(args.device),
                args.steps,
                args.threshold,
                args.chunk,
                args.legacy_shift,
            )
            preds = []
            for row, v, step in zip(rows, xy.cpu().numpy() / scale, k.tolist()):
                preds.append(
                    dict(
                        id=row["id"],
                        image_id=im["id"],
                        offset=v.tolist(),
                        steps=step,
                        footprint_mask=[
                            (ring - v).flatten().tolist() for ring in polygons(row["roof_mask"])
                        ],
                    )
                )
            output.extend(preds)
            if args.visualize:
                folder = Path(args.visualize)
                folder.mkdir(parents=True, exist_ok=True)
                overlay(image, rows, preds).save(folder / f"{len(output):07d}.png")
    dst = Path(args.output)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"annotations": output}, allow_nan=False), encoding="utf8")
    print(f"Saved {len(output)} predictions to {dst}")


def evaluate(annotations, predictions):
    gt = {a["id"]: a for _, rows in read_data(annotations) for a in rows}
    seen = set()
    errors = []
    bins = [[] for _ in range(11)]
    for a in json.loads(Path(predictions).read_bytes())["annotations"]:
        key = a["id"]
        if key in seen or key not in gt or gt[key]["image_id"] != a["image_id"]:
            raise ValueError(f"Duplicate, unknown or mismatched ID {key}")
        seen.add(key)
        ref, v = gt[key]["offset"], a["offset"]
        if len(ref) != 2 or len(v) != 2 or not all(math.isfinite(u) for u in [*ref, *v]):
            raise ValueError("Invalid offset")
        length, estimated = math.hypot(*ref), math.hypot(*v)
        # AE is zero for undefined directions, matching the published convention.
        angle = 0.0
        if length and estimated:
            angle = math.atan2(abs(ref[0] * v[1] - ref[1] * v[0]), ref[0] * v[0] + ref[1] * v[1])
        item = (math.dist(ref, v), abs(length - estimated), angle)
        errors.append(item)
        if length > 100:
            bins[10].append(item)
        elif length % 10:
            bins[int(length // 10)].append(item)
    result = dict(
        total=len(gt),
        matched=len(errors),
        missing=len(gt) - len(errors),
        bin_counts=list(map(len, bins)),
    )
    for i, metric in enumerate(("EPE", "LE", "AE")):
        means = [sum(row[i] for row in b) / len(b) if b else None for b in bins]
        result["a" + metric] = sum(row[i] for row in errors) / len(errors) if errors else None
        result["m" + metric] = sum(means) / 11 if all(bins) else None
        result["bin_" + metric.lower()] = means
    return result
