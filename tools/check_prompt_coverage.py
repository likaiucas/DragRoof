"""Check that off-image and coincident prompts survive the BONAI test pipeline."""

import copy
import json
import sys
import tempfile
from pathlib import Path

import mmcv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmdet.datasets import build_dataset  # noqa: E402


def main():
    cfg = mmcv.Config.fromfile(str(ROOT / "configs/_base_/datasets/osm_drag_instance.py"))
    data = json.loads((ROOT / "demo/train.json").read_bytes())
    first = data["annotations"][0]
    outside = copy.deepcopy(first)
    outside.update(
        id=101, bbox=[-40, 20, 10, 10], segmentation=[[-40, 20, -30, 20, -30, 30, -40, 30]]
    )
    data["annotations"] = [first, outside, dict(first, id=102)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.json"
        path.write_text(json.dumps(data))
        test = cfg.data.test
        test.update(
            ann_file=str(path),
            img_prefix=str(ROOT / "demo"),
            test_mode=True,
            bbox_type="roof",
            mask_type="roof",
        )
        ds = build_dataset(test)
        sample = ds[0]
        assert sample["img_metas"][0].data["prompt_ids"] == [first["id"], 101, 102]
        masks = sample["gt_masks"][0]
        assert len(masks) == len(sample["gt_bboxes"][0]) == 3
        assert masks[0].bool().any() and not masks[1].bool().any() and masks[2].bool().any()
        test.test_mode = False
        assert len(build_dataset(test).get_ann_info(0)["bboxes"]) == 2
    print("Prompt coverage and training filter checks passed")


if __name__ == "__main__":
    main()
