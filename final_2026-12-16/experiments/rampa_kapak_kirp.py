"""Export padded cap crops as a separate local experiment dataset."""

import argparse
import csv
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ANGLES = np.linspace(0, 2 * np.pi, 64, endpoint=False)
COS, SIN = np.cos(ANGLES), np.sin(ANGLES)


def best_ellipse(candidates, gx, gy):
    cx, cy, rx, ry = candidates.T[:, :, None]
    x = np.rint(cx + rx * COS).astype(np.int32)
    y = np.rint(cy + ry * SIN).astype(np.int32)
    height, width = gx.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    sx, sy = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    # Sample the gradient normal to each ellipse, clipping very strong edges.
    normal_x, normal_y = COS / rx, SIN / ry
    magnitude = np.abs(gx[sy, sx] * normal_x + gy[sy, sx] * normal_y)
    magnitude /= np.hypot(normal_x, normal_y)
    edge = (np.minimum(magnitude, 110) * inside).reshape(-1, 4, 16).mean(axis=2)
    # Reward support on multiple sides instead of following a single rail or shadow.
    support = 0.7 * edge.mean(axis=1) + 0.3 * edge.min(axis=1)
    index = int(np.argmax(support))
    return candidates[index], float(support[index])


def crop_box(image):
    gray = np.asarray(image.convert("L").resize((320, 240), Image.Resampling.BILINEAR))
    gray = cv2.GaussianBlur(gray, (5, 5), 1)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    grid = np.array(list(product(range(85, 264, 7), range(77, 131, 6),
                                 range(48, 84, 5), range(70, 106, 5))))
    center, _ = best_ellipse(grid, gx, gy)
    offsets = list(product(range(-5, 6, 2), repeat=4))
    (cx, cy, rx, ry), support = best_ellipse(center + offsets, gx, gy)
    sx, sy = image.width / 320, image.height / 240
    pad = 1.13
    box = (max(0, int(sx * (cx - pad * rx))),
           max(0, int(sy * (cy - pad * ry))),
           min(image.width, int(np.ceil(sx * (cx + pad * rx)))),
           min(image.height, int(np.ceil(sy * (cy + pad * ry)))))
    edge_clipped = cx - rx < 0 or cx + rx >= 320 or cy - ry < 0 or cy + ry >= 240
    return box, support, edge_clipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs" / "kapak_veri")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [path for label in ("saglam", "kusurlu") for path in sorted((args.input / label).glob("*.jpg"))]
    if not files:
        parser.error("No input photos found.")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "kirpma_kaydi.csv").open("w", encoding="utf-8", newline="") as record:
        writer = csv.writer(record)
        writer.writerow(("photo", "left", "top", "right", "bottom", "edge_support", "review"))
        for path in files:
            with Image.open(path) as original:
                box, support, edge_clipped = crop_box(original)
                # Keep a margin and retain the original aspect ratio.
                crop = original.convert("RGB").crop(box)
                target = args.output / path.relative_to(args.input)
                target.parent.mkdir(exist_ok=True)
                crop.save(target, quality=95)
            review = "edge" if edge_clipped else "weak_edge" if support < 25 else ""
            writer.writerow((path.relative_to(args.input).as_posix(), *box, round(support, 2), review))
    print(f"Saved {len(files)} cropped copies to {args.output}")


if __name__ == "__main__":
    main()
