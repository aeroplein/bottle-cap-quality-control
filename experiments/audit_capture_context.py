"""Check whether the corner-only probe includes labelled defect pixels.

Companion to audit_defect_types.py; reads masks only for auditing, not training.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_dir():
        raise FileNotFoundError(output)
    split = json.loads((PROJECT / "outputs/defect_type_classifier/split.json").read_text(encoding="utf-8"))
    rows = []
    for part, records in split.items():
        for record in records:
            image = Path(record["image"])
            with Image.open(image.with_suffix(".png")) as handle:
                mask = np.asarray(handle.convert("L")) > 0
            h, w = mask.shape
            # Same four 51x51 blocks as the RGB256 probe, mapped to native mask.
            y, x = int(np.ceil(h * 51 / 256)), int(np.ceil(w * 51 / 256))
            corners = np.zeros_like(mask)
            corners[:y, :x] = corners[:y, -x:] = corners[-y:, :x] = corners[-y:, -x:] = True
            rows.append({"image": str(image), "type": record["type"], "split": part,
                         "defect_pixels": int(mask.sum()), "defect_pixels_in_corners": int((mask & corners).sum())})
    with (output / "corner_mask_coverage.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {"images": len(rows), "images_with_defect_in_corners": sum(r["defect_pixels_in_corners"] > 0 for r in rows),
               "corner_defect_pixels": sum(r["defect_pixels_in_corners"] for r in rows),
               "checked_against": "native resolution ground-truth PNG masks; corner extent 51/256 per side",
               "warning": "Mask absence in corners does not rule out unannotated differences or cap/reflection cues",
               "class_counts": dict(Counter(r["type"] for r in rows))}
    (output / "corner_mask_coverage.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    classes = sorted({row["type"] for row in rows})
    canvas = Image.new("RGB", (1000, 340 * len(classes)), "white")
    draw = ImageDraw.Draw(canvas)
    for row_no, label in enumerate(classes):
        for column, part in enumerate(("train", "validation", "test")):
            entry = next(row for row in rows if row["type"] == label and row["split"] == part)
            with Image.open(entry["image"]) as handle:
                image = handle.convert("RGB").resize((280, 280), Image.Resampling.BILINEAR)
            marker = ImageDraw.Draw(image)
            side = int(280 * 51 / 256)
            for box in ((0, 0, side, side), (280-side, 0, 279, side), (0, 280-side, side, 279), (280-side, 280-side, 279, 279)):
                marker.rectangle(box, outline="#dc7d00", width=3)
            x, y = column * 330 + 20, row_no * 340
            canvas.paste(image, (x, y + 40))
            draw.text((x, y + 10), f"{label} | {part} | {Path(entry['image']).parent.name}", fill="black")
    canvas.save(output / "corner_probe_examples.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
