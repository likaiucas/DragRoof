"""Create original geometric roof prompts and synthetic ground truth."""

import json
from pathlib import Path

from PIL import Image, ImageDraw


def generate(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    image = Image.new("RGB", (512, 512), "#8c9977")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 222, 512, 278), fill="#535859")
    for x in range(0, 512, 36):
        draw.rectangle((x, 249, x + 20, 251), fill="#e8e2ce")
    annotations = []
    for idx, (x, y, w, h, dx, dy) in enumerate(
        [(50, 35, 154, 92, -12, -32), (288, 40, 140, 96, -18, -51), (67, 321, 245, 101, -10, -25)],
        1,
    ):
        roof = [x, y, x + w, y, x + w, y + h, x, y + h]
        foot = [a - (dx if i % 2 == 0 else dy) for i, a in enumerate(roof)]
        building = [
            x,
            y,
            x + w,
            y,
            x + w - dx,
            y - dy,
            x + w - dx,
            y + h - dy,
            x - dx,
            y + h - dy,
            x,
            y + h,
        ]
        draw.polygon(building, fill="#8b6a53")
        draw.polygon(roof, fill="#ded7c5", outline="#514744", width=3)
        draw.line((x, y + h // 2, x + w, y + h // 2), fill="#968570", width=2)
        draw.rectangle((x + 15, y + 12, x + 45, y + 25), fill="#8f9898")
        annotations.append(
            dict(
                id=idx,
                image_id=1,
                roof_mask=roof,
                footprint_mask=foot,
                building_mask=building,
                offset=[dx, dy],
            )
        )
    image.save(folder / "example.png")
    data = {
        "images": [dict(id=1, file_name="example.png", width=512, height=512)],
        "annotations": annotations,
    }
    (folder / "example.json").write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    generate(Path(__file__).parent)
