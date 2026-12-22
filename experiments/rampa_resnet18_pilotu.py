"""Try frozen ResNet18 features on the existing exploratory ramp split."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Compose, Normalize, ToTensor

from rampa_veri_tanilama import CROP, CROPS, DATA, ROOT, read_rows


def embed(model, device, transform, rows, root, background_width=None):
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            images = []
            for row in rows[start:start + 16]:
                path = root / row["image_path"]
                key = "sha256" if background_width is not None else "input_sha256"
                if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                    raise ValueError(f"Image differs from the split manifest: {path}")
                with Image.open(path) as photo:
                    image = photo.convert("RGB")
                    if background_width is not None:
                        image = image.crop((0, 0, background_width, photo.height))
                    image = ImageOps.pad(image, (224, 224), Image.Resampling.BILINEAR, color=(124, 116, 104))
                    images.append(transform(image))
            vectors.append(model(torch.stack(images).to(device)).cpu().numpy())
    return np.concatenate(vectors)


def metrics(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    rows = read_rows(CROP / "split.csv")
    train = [row for row in rows if row["split"] == "train"
             or (row["split"] == "validation" and row["label"] == "1")]
    calibration = [row for row in rows if row["split"] == "validation" and row["label"] == "0"]
    holdout = [row for row in rows if row["split"] == "holdout"]
    train_labels = np.array([int(row["label"]) for row in train])
    holdout_labels = np.array([int(row["label"]) for row in holdout])
    background_width = min(96, min(int(row["left"]) for row in read_rows(CROPS / "kirpma_kaydi.csv")))
    if background_width < 24:
        raise ValueError("The left background strip is too narrow.")

    torch.hub.set_dir(str(ROOT / "model-cache" / "hub"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.IMAGENET1K_V1
    preprocessing = weights.transforms()
    transform = Compose([ToTensor(), Normalize(preprocessing.mean, preprocessing.std)])
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False).to(device).eval()

    output.mkdir(parents=True, exist_ok=False)
    results = {
        "feature_extractor": "ResNet18 ImageNet1K_V1, frozen global pooled features",
        "classifier": "Class-balanced logistic regression (C=1)",
        "train": {"normal": int(sum(train_labels == 0)), "defect": int(sum(train_labels == 1))},
        "calibration_normal": len(calibration),
        "holdout": {"normal": int(sum(holdout_labels == 0)), "defect": int(sum(holdout_labels == 1))},
        "background_strip_width_px": background_width,
        "limitation": "Previously inspected, filename-batch-confounded holdout; physical cap IDs unavailable.",
    }
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("input", "split", "image_path", "label", "defect_probability"))
        for name, root, strip in (("cropped_cap", CROPS, None), ("left_background", DATA, background_width)):
            print(f"Extracting {name} features on {device}.", flush=True)
            vectors = embed(model, device, transform, train + calibration + holdout, root, strip)
            classifier = make_pipeline(StandardScaler(), LogisticRegression(
                C=1, class_weight="balanced", max_iter=2000,
            ))
            classifier.fit(vectors[:len(train)], train_labels)
            probabilities = classifier.predict_proba(vectors[len(train):])[:, 1]
            normal_scores = probabilities[:len(calibration)]
            scores = probabilities[len(calibration):]
            results[name] = {
                "default_threshold": metrics(holdout_labels, scores, 0.5),
                "normal_calibrated_threshold": metrics(holdout_labels, scores, np.quantile(normal_scores, 0.99)),
            }
            for split, subset, values in (("calibration", calibration, normal_scores), ("holdout", holdout, scores)):
                writer.writerows((name, split, row["image_path"], row["label"], value)
                                 for row, value in zip(subset, values))
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
