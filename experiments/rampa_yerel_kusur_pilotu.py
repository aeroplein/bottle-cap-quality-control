"""Compare two local-feature baselines and their background controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.feature import local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Compose, Normalize, ToTensor

from rampa_resnet18_pilotu import CROP, CROPS, DATA, ROOT, embed, metrics, read_rows


class LocalResNet18(torch.nn.Module):
    """Summarize average and strong responses from intermediate feature maps."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, images):
        network = self.backbone
        stem = network.maxpool(network.relu(network.bn1(network.conv1(images))))
        first = network.layer1(stem)
        second = network.layer2(first)
        descriptors = []
        for feature_map in (first, second):
            height, width = feature_map.shape[-2:]
            center = feature_map[:, :, height // 7:height - height // 7, width // 7:width - width // 7]
            locations = center.flatten(2)
            top = locations.topk(max(1, locations.shape[2] // 10), dim=2).values
            descriptors.extend((locations.mean(dim=2), top.mean(dim=2)))
        return torch.cat(descriptors, dim=1)


def lbp_features(rows, directory, background_width=None):
    vectors = []
    axis = np.linspace(-1, 1, 128)
    center = axis[:, None] ** 2 + axis[None, :] ** 2 <= 0.85 ** 2
    for row in rows:
        path = directory / row["image_path"]
        key = "sha256" if background_width is not None else "input_sha256"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
            raise ValueError(f"Image differs from the split manifest: {path}")
        with Image.open(path) as photo:
            gray = photo.convert("L")
            if background_width is not None:
                gray = gray.crop((0, 0, background_width, gray.height))
            pixels = np.asarray(gray.resize((128, 128), Image.Resampling.BILINEAR))
        histograms = []
        for radius in (1, 2, 4):
            points = 8 * radius
            codes = local_binary_pattern(pixels, points, radius, method="uniform").astype(int)
            hist = np.bincount(codes[center], minlength=points + 2)
            histograms.append(hist / hist.sum())
        vectors.append(np.concatenate(histograms))
    return np.stack(vectors)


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
    local_model = LocalResNet18(resnet18(weights=weights)).requires_grad_(False).to(device).eval()
    output.mkdir(parents=True, exist_ok=False)
    results = {
        "train": {"normal": int(sum(train_labels == 0)), "defect": int(sum(train_labels == 1))},
        "calibration_normal": len(calibration),
        "holdout": {"normal": int(sum(holdout_labels == 0)), "defect": int(sum(holdout_labels == 1))},
        "classifier": "Class-balanced logistic regression (C=1)",
        "background_strip_width_px": background_width,
        "limitation": "Previously inspected evaluation images, class correlated with capture batch, no physical cap IDs.",
        "methods": {},
    }
    all_rows = train + calibration + holdout
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("method", "input", "split", "image_path", "label", "defect_probability"))
        for method in ("lbp", "local_resnet18"):
            results["methods"][method] = {}
            for name, directory, strip in (("cropped_cap", CROPS, None), ("left_background", DATA, background_width)):
                print(f"Extracting {method} from {name}.", flush=True)
                if method == "lbp":
                    vectors = lbp_features(all_rows, directory, strip)
                else:
                    vectors = embed(local_model, device, transform, all_rows, directory, strip)
                classifier = make_pipeline(StandardScaler(), LogisticRegression(
                    C=1, class_weight="balanced", max_iter=2000,
                ))
                classifier.fit(vectors[:len(train)], train_labels)
                probabilities = classifier.predict_proba(vectors[len(train):])[:, 1]
                normal_scores = probabilities[:len(calibration)]
                scores = probabilities[len(calibration):]
                results["methods"][method][name] = {
                    "default_threshold": metrics(holdout_labels, scores, 0.5),
                    "normal_calibrated_threshold": metrics(holdout_labels, scores, np.quantile(normal_scores, 0.99)),
                }
                for split, subset, values in (("calibration", calibration, normal_scores),
                                              ("holdout", holdout, scores)):
                    writer.writerows((method, name, split, row["image_path"], row["label"], value)
                                     for row, value in zip(subset, values))
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
