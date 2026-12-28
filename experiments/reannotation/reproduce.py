import collections
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon

base = Path(__file__).resolve().parent
out = base / "recomputed"
out.mkdir(exist_ok=True)
d = json.loads((base / "repeat/annotations.json").read_bytes())
with (base / "repeat/review.csv").open(encoding="utf-8-sig", newline="") as f:
    review = list(csv.DictReader(f))
ref = json.loads((base / "reference.json").read_bytes())


def indexed(a):
    b = {r["id"]: r for r in a}
    assert len(b) == len(a)
    return b


ims = indexed(d["images"])
orig = indexed(ref["annotations"])
new = indexed(d["annotations"])
manifest = {
    int(r["image_id"]): r
    for r in csv.DictReader((base / "manifest.csv").open(encoding="utf-8-sig"))
}
assert (
    len(ims) == len(review) == len(manifest) == len(set(int(r["image_id"]) for r in review)) == 50
)
assert new.keys() == orig.keys() and len(new) == 2855
for row in review:
    i = int(row["image_id"])
    assert (
        row["completed"] == "yes"
        and not row["pending_ids"]
        and row["file_name"] == ims[i]["file_name"] == manifest[i]["filename"]
    )
    part = [a for a in new.values() if a["image_id"] == i]
    assert int(row["instances"]) == len(part) == int(manifest[i]["buildings"])
    for flag, col in [("uncertain", "uncertain_ids"), ("unresolved", "unresolvable_ids")]:
        assert {a["id"] for a in part if a["review_status"] == flag} == set(
            map(int, row[col].split())
        )
for item in manifest.values():
    image = base / "images" / item["filename"]
    if image.exists() and hashlib.sha256(image.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError("Image digest mismatch: " + image.name)


def arr(a, key):
    return np.asarray(a[key], dtype=float).reshape(-1, 2)


def poly(points):
    p = Polygon(points)
    return (p, 0) if p.is_valid else (make_valid(p), 1)


rows = []
for k, a in new.items():
    b = orig[k]
    i = a["image_id"]
    status = a["review_status"]
    assert i == b["image_id"] and a["file_name"] == ims[i]["file_name"]
    assert status in ("confirmed", "uncertain", "unresolved")
    roof = arr(a, "roof_mask")
    assert np.array_equal(roof, arr(b, "roof_mask"))
    f = arr(b, "footprint_mask")
    old = np.array(b["offset"])
    geom = np.max(np.linalg.norm(roof - f - old, axis=1))
    r = dict(
        source=manifest[i]["source"],
        image=i,
        file=a["file_name"],
        id=k,
        status=status,
        ref_x=old[0],
        ref_y=old[1],
        ref_geom_max_residual=geom,
    )
    rows.append(r)
    if status == "unresolved":
        assert a["offset"] is None
        continue
    v = np.array(a["offset"])
    foot = arr(a, "footprint_mask")
    assert np.max(abs(roof - foot - v)) < 1e-7
    x, m = poly(f)
    y, n = poly(foot)
    assert x.area > 0 and y.area > 0
    inter = x.intersection(y).area
    iou = inter / (x.area + y.area - inter)
    e = math.dist(v, old)
    assert 0 <= iou <= 1.00000001 and math.isfinite(e)
    r.update(
        new_x=v[0],
        new_y=v[1],
        distance=e,
        iou=iou,
        geometry_repaired=int(m + n > 0),
        passed=int(iou > 0.85 and e < 5),
        review=int(iou <= 0.85 or e >= 5),
        reannotate=int(e > 10),
    )


def save(name, records):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)


def stats(part, group):
    ds = collections.Counter(r["status"] for r in part)
    rec = dict(
        group=group,
        total=len(part),
        confirmed=ds["confirmed"],
        uncertain=ds["uncertain"],
        unresolved=ds["unresolved"],
    )
    pairs = [r for r in part if "distance" in r]
    rec.update(n=len(pairs), images=len(set(r["image"] for r in pairs)))
    if not pairs:
        return rec
    e = np.array([r["distance"] for r in pairs])
    u = np.array([r["iou"] for r in pairs])
    rec.update(
        mean_px=e.mean(),
        median_px=np.median(e),
        p90=np.percentile(e, 90),
        p95=np.percentile(e, 95),
        mean_iou=u.mean(),
        median_iou=np.median(u),
        iou_gt085=sum(u > 0.85),
        joint_pass=sum((e < 5) & (u > 0.85)),
        review=sum((e >= 5) | (u <= 0.85)),
        zero_new=sum(r["new_x"] == r["new_y"] == 0 for r in pairs),
        repairs=sum(r["geometry_repaired"] for r in pairs),
        geom_gt2=sum(r["ref_geom_max_residual"] > 2 for r in pairs),
    )
    for t in [5, 10, 15]:
        rec["lt" + str(t)] = sum(e < t)
        rec["gt" + str(t)] = sum(e > t)
        rec["pct_gt" + str(t)] = 100 * np.mean(e > t)
    return rec


save("pairs", rows)
save(
    "review_priority",
    sorted(
        [r for r in rows if r.get("review") or r["status"] != "confirmed"],
        key=lambda r: -r.get("distance", -1),
    ),
)
save("images", [stats([r for r in rows if r["image"] == i], i) for i in ims])
summary = []
for g in ["All", "Shanghai", "Xian", "UAV", "IRSAMap"]:
    p = [r for r in rows if g == "All" or r["source"] == g]
    summary.append(stats(p, g))
    for t in ["confirmed", "uncertain"]:
        summary.append(stats([r for r in p if r["status"] == t], g + "_" + t))
summary.append(
    stats([r for r in rows if r["ref_geom_max_residual"] <= 2], "reference_residual_le2")
)
save("summary", summary)

bins = []
for lo, hi in [(-1, 5), (5, 10), (10, 15), (15, math.inf), (10, math.inf)]:
    vals = [r["iou"] for r in rows if "distance" in r and lo < r["distance"] <= hi]
    bins.append(
        dict(
            lower_exclusive=lo,
            upper_inclusive=hi,
            n=len(vals),
            median_iou=np.median(vals),
            iou_le085=sum(x <= 0.85 for x in vals),
        )
    )
save("bands", bins)
save("over10", sorted([r for r in rows if r.get("reannotate")], key=lambda r: -r["distance"]))
save("unresolved", [r for r in rows if r["status"] == "unresolved"])
save(
    "zero_check",
    [r for r in rows if r.get("new_x") == r.get("new_y") == 0 and (r["ref_x"] or r["ref_y"])],
)
save("reference_check", [r for r in rows if r["ref_geom_max_residual"] > 2])
for g in ("Shanghai", "Xian", "UAV", "IRSAMap"):
    a = next(x for x in summary if x["group"] == g)
    print(g, *(round(float(a[k]), 3) for k in ["median_px", "mean_iou", "pct_gt10", "joint_pass"]))
