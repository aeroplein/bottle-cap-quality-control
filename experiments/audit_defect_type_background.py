"""Paired inference-only background interventions on the SAVED type model.

Checks dependence of the existing model, not a newly trained corner classifier.
Input interventions can cause distribution shift; they are diagnostic only.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from defect_types import linear_probabilities, new_extractor, pool_features, sha256
from prototype import device_for, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_dir():
        raise FileNotFoundError(output)
    source = PROJECT / "outputs/defect_type_classifier"
    artifact_path = source / "model.npz"
    before = sha256(artifact_path)
    with np.load(artifact_path, allow_pickle=False) as artifact:
        classes = artifact["classes"].tolist()
        parameters = {key: artifact[key] for key in ("mean", "scale", "coef", "intercept")}
    config = load_config(PROJECT / "config.json")
    if config["image_size"] != 256:
        raise ValueError("This audit defines fixed RGB256 background interventions")
    split = json.loads((source / "split.json").read_text(encoding="utf-8"))
    rows = [dict(row, split=name) for name in ("validation", "test") for row in split[name]]
    tensors = {key: [] for key in ("original", "corners_black", "outside_cap_black")}
    masks_removed = []
    examples = []
    for row in rows:
        with Image.open(row["image"]) as handle:
            pixels = np.asarray(handle.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)).copy()
        corners = pixels.copy()
        corners[:51, :51] = corners[:51, -51:] = corners[-51:, :51] = corners[-51:, -51:] = 0
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        contours, _ = cv2.findContours((gray > 20).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        keep = np.zeros((256, 256), np.uint8)
        cv2.drawContours(keep, [max(contours, key=cv2.contourArea)], -1, 1, -1)
        keep = cv2.dilate(keep, np.ones((7, 7), np.uint8)) > 0
        silhouette = pixels.copy(); silhouette[~keep] = 0
        with Image.open(Path(row["image"]).with_suffix(".png")) as handle:
            gt = np.asarray(handle.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
        masks_removed.append({"image": row["image"], "split": row["split"], "gt_pixels_resized": int(gt.sum()),
                              "gt_pixels_removed_by_cap_crop": int((gt & ~keep).sum())})
        variants = {"original": pixels, "corners_black": corners, "outside_cap_black": silhouette}
        for key, variant in variants.items():
            tensors[key].append(TF.normalize(TF.to_tensor(variant), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        if len(examples) < 3 and row["type"] not in {r["type"] for r in examples}:
            examples.append({"type": row["type"], "variants": variants})
    extractor = new_extractor(config)
    predictions = {key: [] for key in tensors}
    for key, images in tensors.items():
        with torch.inference_mode():
            for start in range(0, len(images), config["batch_size"]):
                batch = torch.stack(images[start:start + config["batch_size"]]).to(device_for(config))
                features = pool_features(extractor(batch)).cpu().numpy()
                probabilities = linear_probabilities(features, **parameters)
                predictions[key].extend(classes[int(index)] for index in probabilities.argmax(axis=1))
        print(f"Paired saved-model inference: {key} complete", flush=True)
    summary = {"scope": "paired existing validation/test images; saved classifier unchanged; no retraining",
               "interventions": {"corners_black": "Four 51x51 RGB256 corners set to zero",
                                  "outside_cap_black": "Largest grayscale>20 external contour, filled +3px margin; outside set to zero"},
               "metrics": {}, "gt_images_with_pixels_removed": sum(r["gt_pixels_removed_by_cap_crop"] > 0 for r in masks_removed),
               "warning": "Intervention distribution shift and contour error limit causal interpretation"}
    detailed = []
    for part in ("validation", "test"):
        members = [i for i, row in enumerate(rows) if row["split"] == part]
        with (source / f"{part}_predictions.csv").open(encoding="utf-8", newline="") as handle:
            expected = {r["image"]: r["predicted_type"] for r in csv.DictReader(handle)}
        assert all(expected[rows[i]["image"]] == predictions["original"][i] for i in members)
        summary["metrics"][part] = {}
        for key, predicted in predictions.items():
            from sklearn.metrics import accuracy_score, f1_score
            actual = [rows[i]["type"] for i in members]
            guessed = [predicted[i] for i in members]
            summary["metrics"][part][key] = {"images": len(members), "accuracy": float(accuracy_score(actual, guessed)),
                "macro_f1": float(f1_score(actual, guessed, labels=classes, average="macro", zero_division=0)),
                "changed_decisions_from_original": sum(predicted[i] != predictions["original"][i] for i in members)}
    for i, row in enumerate(rows):
        detailed.append({"image": row["image"], "split": row["split"], "true_type": row["type"],
                         **{key: values[i] for key, values in predictions.items()}, **{k:v for k,v in masks_removed[i].items() if k not in ("image", "split")}})
    with (output / "background_intervention_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detailed[0])); writer.writeheader(); writer.writerows(detailed)
    canvas = Image.new("RGB", (930, len(examples) * 300), "white")
    draw = ImageDraw.Draw(canvas)
    for index, example in enumerate(examples):
        for column, (key, variant) in enumerate(example["variants"].items()):
            canvas.paste(Image.fromarray(variant), (column * 310 + 20, index * 300 + 35))
            draw.text((column * 310 + 20, index * 300 + 10), f"{example['type']} | {key}", fill="black")
    canvas.save(output / "background_intervention_examples.png")
    summary["model_unchanged"] = sha256(artifact_path) == before
    assert summary["model_unchanged"]
    (output / "background_interventions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
