"""Legacy linear defect-type baseline and optional type-backend dispatch.

The existing anomaly split/checkpoints are never modified. Defective images in
that previously inspected split form a NEW, object-disjoint development split.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(PROJECT / "model-cache"))

import numpy as np
import sklearn
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from prototype import ImageDataset, Sample, device_for, load_config, load_samples
from model.feature_extractor import FeatureExtractor

FEATURE_SPEC = "wide_resnet50_2_IMAGENET1K_V1_layer2_layer3_patch3_avg2x2_max1x1_v1"
UNKNOWN_TYPE = "unknown"


def apply_type_threshold(result: dict, config: dict, backend: str) -> dict:
    """Abstain on low-scoring type predictions, keeping the original scores."""
    threshold = config.get("defect_type_min_scores", {}).get(backend)
    if threshold is None:
        return result
    if (isinstance(threshold, bool) or not isinstance(threshold, (float, int))
            or not 0 < threshold <= 1):
        raise ValueError(f"Invalid defect-type score threshold for {backend}: {threshold}")
    candidate = result["predicted_type"]
    score = result["class_scores"][candidate]
    if not math.isfinite(score):
        raise ValueError("Non-finite defect-type score")
    rejected = score < threshold
    return {**result, "predicted_type": UNKNOWN_TYPE if rejected else candidate,
            "candidate_type": candidate, "candidate_score": score, "min_score": threshold,
            "rejected": rejected, "scope": "exploratory_defect_types_with_abstention",
            "score_note": "Uncalibrated class scores; unknown means the best score is below the threshold"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classifier_path(config: dict) -> Path:
    if config.get("defect_type_backend", "linear") == "supersimplenet":
        from supersimplenet_types import type_model_path
        return type_model_path(config)
    path = Path(config.get("defect_type_model", "outputs/defect_type_classifier/model.npz"))
    return path if path.is_absolute() else PROJECT / path


def load_type_classifier(path: Path, config: dict):
    backend = config.get("defect_type_backend", "linear")
    if backend == "supersimplenet":
        from supersimplenet_types import SuperSimpleNetTypeClassifier
        return SuperSimpleNetTypeClassifier(path, config)
    if backend != "linear":
        raise ValueError(f"Unknown defect_type_backend: {backend}")
    return DefectTypeClassifier(path, config)


def split_defects(samples: list[Sample], seed: int):
    """Stratify physical objects, reserving at least one per supported class/part."""
    classes = sorted({s.anomaly_class for s in samples if s.label == 1})
    partitions = {key: [] for key in ("train", "validation", "test")}
    unsupported = {}
    object_labels = {}
    for sample in samples:
        if sample.label != 1:
            continue
        previous = object_labels.setdefault(sample.object_id, sample.anomaly_class)
        if previous != sample.anomaly_class:
            raise ValueError(f"Conflicting defect labels for object {sample.object_id}")
    rng = random.Random(seed)
    for name in classes:
        rows = [s for s in samples if s.label == 1 and s.anomaly_class == name]
        groups = sorted({s.object_id for s in rows})
        if len(groups) < 3:
            unsupported[name] = {"images": len(rows), "objects": len(groups),
                                 "reason": "Need at least 3 physical objects for train/validation/test"}
            continue
        rng.shuffle(groups)
        n_test = max(1, round(len(groups) * 0.2))
        n_val = min(max(1, round(len(groups) * 0.2)), len(groups) - n_test - 1)
        assignment = {g: "test" if i < n_test else
                      "validation" if i < n_test + n_val else "train"
                      for i, g in enumerate(groups)}
        for row in rows:
            partitions[assignment[row.object_id]].append(row)
    supported = sorted({s.anomaly_class for s in partitions["train"]})
    if len(supported) < 2:
        raise ValueError("Need at least two defect types with at least 3 objects each")
    return partitions, unsupported


def new_extractor(config: dict):
    return FeatureExtractor("wide_resnet50_2", ["layer2", "layer3"], 3,
                            (config["image_size"], config["image_size"])).to(device_for(config)).eval()


def pool_features(features: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.nn.functional.adaptive_avg_pool2d(features, 2).flatten(1),
                      torch.nn.functional.adaptive_max_pool2d(features, 1).flatten(1)), dim=1)


def extract_features(extractor, samples: list[Sample], config: dict) -> np.ndarray:
    loader = DataLoader(ImageDataset(samples, config["image_size"]),
                        batch_size=config["batch_size"], shuffle=False, num_workers=0)
    vectors = []
    with torch.inference_mode():
        for images, _ in loader:
            vectors.append(pool_features(extractor(images.to(device_for(config)))).cpu().numpy())
    return np.concatenate(vectors)


class DefectTypeClassifier:
    def __init__(self, path: Path, config: dict):
        self.manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if self.manifest.get("status") != "completed":
            raise ValueError("Defect-type training has not completed")
        if self.manifest["feature_spec"] != FEATURE_SPEC or self.manifest["image_size"] != config["image_size"]:
            raise ValueError("Defect-type feature specification/image size does not match config")
        if self.manifest["model_sha256"] != sha256(path):
            raise ValueError("Defect-type model and manifest do not match")
        with np.load(path, allow_pickle=False) as data:
            self.classes = data["classes"].tolist()
            self.mean, self.scale = data["mean"], data["scale"]
            self.coef, self.intercept = data["coef"], data["intercept"]
        self.extractor = new_extractor(config)

    def predict(self, image: Image.Image, config: dict) -> dict:
        # Same RGB resize/normalization as ImageDataset, without temporary files.
        from torchvision.transforms import functional as TF
        resized = image.convert("RGB").resize((config["image_size"], config["image_size"]), Image.Resampling.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(resized), [0.485, 0.456, 0.406],
                              [0.229, 0.224, 0.225]).unsqueeze(0).to(device_for(config))
        with torch.inference_mode():
            vector = pool_features(self.extractor(tensor)).cpu().numpy()
        probs = linear_probabilities(vector, self.mean, self.scale, self.coef, self.intercept)[0]
        index = int(probs.argmax())
        result = {"status": "predicted", "predicted_type": self.classes[index],
                "class_scores": dict(zip(self.classes, map(float, probs))),
                "unsupported_types": sorted(self.manifest["unsupported_types"]),
                "scope": "exploratory_known_defect_types",
                "score_note": "Relative classifier scores; not calibrated confidence or unknown-type detection"}
        return apply_type_threshold(result, config, "linear")


def linear_probabilities(features, mean, scale, coef, intercept):
    logits = ((features - mean) / scale) @ coef.T + intercept
    if logits.shape[1] == 1:
        # sklearn's binary LogisticRegression stores only the positive logit.
        logits = np.concatenate((np.zeros_like(logits), logits), axis=1)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def predict_defect_type(image, anomaly_prediction: str | None, config: dict, classifier=None):
    if anomaly_prediction != "anomalous":
        return {"status": "normal" if anomaly_prediction == "normal" else "anomaly_threshold_missing",
                "predicted_type": None}
    path = classifier_path(config)
    if classifier is None and not path.is_file():
        return {"status": "model_missing", "predicted_type": None}
    # An optional second stage must never discard a completed anomaly result.
    try:
        classifier = classifier or load_type_classifier(path, config)
        return classifier.predict(image, config)
    except Exception as error:
        return {"status": "unavailable", "predicted_type": None,
                "error": f"{type(error).__name__}: {error}"}


def save_json(path: Path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_features(labels, predicted, classes):
    return {"images": len(labels), "accuracy": float(accuracy_score(labels, predicted)),
            "macro_f1": float(f1_score(labels, predicted, labels=classes, average="macro", zero_division=0)),
            "classes": list(classes), "confusion_matrix": confusion_matrix(labels, predicted, labels=classes).tolist(),
            "per_class": classification_report(labels, predicted, labels=classes, output_dict=True, zero_division=0)}


def train(config: dict, output: Path):
    if output.exists():
        raise FileExistsError(f"Use a new output directory; refusing to overwrite {output}")
    split_path = Path(config["split_json"])
    if not split_path.is_file():
        raise FileNotFoundError("Create/review the anomaly data split before training defect types")
    samples = load_samples(config)
    partitions, unsupported = split_defects(samples["train"] + samples["test"], config["seed"])
    protected = {split_path.resolve(), PROJECT / "evaluate.py"}
    for key in ("checkpoint", "app_checkpoint"):
        if key in config:
            path = Path(config[key])
            path = path if path.is_absolute() else PROJECT / path
            protected.update((path.resolve(), (path.parent / "training.json").resolve()))
    original_hashes = {str(path): sha256(path) for path in sorted(protected) if path.is_file()}
    output.mkdir(parents=True, exist_ok=False)
    split = {name: [{"image": str(s.image), "object_id": s.object_id, "type": s.anomaly_class,
                     "source_split": s.split} for s in rows] for name, rows in partitions.items()}
    save_json(output / "split.json", split)
    manifest = {"status": "running", "scope": "exploratory_repartition_of_previously_inspected_defects",
                "feature_spec": FEATURE_SPEC, "image_size": config["image_size"], "seed": config["seed"],
                "source_split": str(split_path), "source_split_sha256": sha256(split_path),
                "split_sha256": sha256(output / "split.json"), "unsupported_types": unsupported,
                "class_counts": {name: dict(Counter(s.anomaly_class for s in rows)) for name, rows in partitions.items()},
                "sklearn_version": sklearn.__version__, "torch_version": str(torch.__version__),
                "classifier": "StandardScaler + balanced LogisticRegression(C=0.1, max_iter=2000)",
                "selection": "Fixed hyperparameters. Fit scaler and classifier on train only.",
                "limitations": ["Not an independent final test or official benchmark",
                                "QS/other unsupported types may be assigned a known type",
                                "Conditional on an image being defective; anomaly gate evaluated separately"]}
    save_json(output / "model.json", manifest)
    extractor = new_extractor(config)
    features = {}
    for name, rows in partitions.items():
        print(f"Extracting {name}: {len(rows)} images", flush=True)
        features[name] = extract_features(extractor, rows, config)
    labels = {name: [s.anomaly_class for s in rows] for name, rows in partitions.items()}
    scaler = StandardScaler().fit(features["train"])
    classifier = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=config["seed"])
    classifier.fit(scaler.transform(features["train"]), labels["train"])
    model_path = output / "model.npz"
    np.savez_compressed(model_path, classes=classifier.classes_, mean=scaler.mean_, scale=scaler.scale_,
                        coef=classifier.coef_, intercept=classifier.intercept_)
    results = {}
    for name in ("validation", "test"):
        probs = linear_probabilities(features[name], scaler.mean_, scaler.scale_, classifier.coef_, classifier.intercept_)
        predicted = classifier.classes_[probs.argmax(axis=1)]
        results[name] = evaluate_features(labels[name], predicted, classifier.classes_)
        with (output / f"{name}_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image", "object_id", "true_type", "predicted_type"])
            writer.writeheader()
            for sample, prediction in zip(partitions[name], predicted):
                writer.writerow({"image": str(sample.image), "object_id": sample.object_id,
                                 "true_type": sample.anomaly_class, "predicted_type": prediction})
    manifest.update(status="completed", model_sha256=sha256(model_path), metrics=results,
                    classes=classifier.classes_.tolist(), feature_dimension=features["train"].shape[1])
    if any(sha256(Path(path)) != digest for path, digest in original_hashes.items()):
        raise RuntimeError("An existing anomaly artifact changed during defect-type training")
    manifest["preserved_anomaly_artifacts_sha256"] = original_hashes
    save_json(output / "model.json", manifest)
    print(json.dumps({"output": str(output), "metrics": results, "unsupported_types": unsupported}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--config", type=Path, default=PROJECT / "config.json")
    parser.add_argument("--output", type=Path, help="New training output directory")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "train":
        if config.get("defect_type_backend", "linear") != "linear":
            parser.error("Active type model is SuperSimpleNet; use supersimplenet_types.py train")
        train(config, (args.output or classifier_path(config).parent).resolve())
    else:
        if args.image is None:
            parser.error("predict requires --image (input assumed defective)")
        classifier = load_type_classifier(classifier_path(config), config)
        with Image.open(args.image) as image:
            print(json.dumps(classifier.predict(image, config), indent=2))


if __name__ == "__main__":
    main()
