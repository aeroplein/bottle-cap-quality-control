"""Compare forced type assignment with validation-only score thresholding."""

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from defect_types import (UNKNOWN_TYPE, apply_type_threshold, classifier_path,
                          evaluate_features, load_type_classifier, sha256)
from prototype import infer, load_config, load_samples, new_model


def infer_types(samples, classifier, config):
    rows = []
    for sample in samples:
        with Image.open(sample.image) as handle:
            image = handle.convert("RGB")
        start = time.perf_counter()
        result = classifier.predict(image, config)
        rows.append({"object_id": sample.object_id, "true_type": sample.anomaly_class,
                     "baseline_type": result["predicted_type"], "class_scores": result["class_scores"],
                     "type_ms": (time.perf_counter() - start) * 1000})
    return rows


def summarize(rows, classes, prediction_key):
    truth = [row["evaluation_type"] for row in rows]
    predictions = [row[prediction_key] for row in rows]
    accepted = [row for row in rows if row[prediction_key] != UNKNOWN_TYPE]
    metrics = evaluate_features(truth, predictions, classes)
    confusion_labels = classes if UNKNOWN_TYPE in classes else [*classes, UNKNOWN_TYPE]
    metrics["confusion_labels"] = confusion_labels
    metrics["confusion_matrix"] = confusion_matrix(truth, predictions, labels=confusion_labels).tolist()
    metrics.update(accepted=len(accepted), rejected=len(rows) - len(accepted),
                   coverage=len(accepted) / len(rows),
                   accepted_accuracy=(sum(row["evaluation_type"] == row[prediction_key] for row in accepted)
                                      / len(accepted)) if accepted else None)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target-coverage", type=float, default=0.95)
    args = parser.parse_args()
    if not 0 < args.target_coverage <= 1:
        parser.error("--target-coverage must be in (0, 1]")
    config = load_config(args.config)
    backend = config.get("defect_type_backend", "linear")
    raw_config = {**config, "defect_type_min_scores": {}}
    type_checkpoint = classifier_path(config)
    classifier = load_type_classifier(type_checkpoint, config)
    split_path = type_checkpoint.parent / "split.json"
    if sha256(split_path) != classifier.manifest["split_sha256"]:
        raise ValueError("Frozen type split hash mismatch")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    all_samples = load_samples(config)
    defects = [s for part in all_samples.values() for s in part if s.label == 1]
    by_image = {s.image.resolve(): s for s in defects}
    parts = {name: [by_image[Path(row["image"]).resolve()] for row in records]
             for name, records in split.items()}
    if any((s.object_id, s.anomaly_class) != (row["object_id"], row["type"])
           for name, records in split.items() for s, row in zip(parts[name], records)):
        raise ValueError("Frozen type records do not match the source data")
    groups = {name: {s.object_id for s in samples} for name, samples in parts.items()}
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
        raise ValueError("Physical objects cross type partitions")
    unknown = [s for s in defects if s.anomaly_class not in classifier.classes]
    if not unknown or any(s.object_id in set.union(*groups.values()) for s in unknown):
        raise ValueError("Expected disjoint unsupported-type examples")

    infer_types([parts["validation"][0]] * config.get("warmup_runs", 5), classifier, raw_config)
    validation = infer_types(parts["validation"], classifier, raw_config)
    # Largest observed cutoff that retains at least the target known coverage.
    scores = sorted(row["class_scores"][row["baseline_type"]] for row in validation)
    threshold = scores[len(scores) - math.ceil(args.target_coverage * len(scores))]
    threshold_config = {"defect_type_min_scores": {backend: threshold}}
    test_samples = parts["test"] + unknown
    test = infer_types(test_samples, classifier, raw_config)
    for row in validation + test:
        row["evaluation_type"] = row["true_type"] if row["true_type"] in classifier.classes else UNKNOWN_TYPE
        result = apply_type_threshold({"predicted_type": row["baseline_type"], "class_scores": row["class_scores"]},
                                      threshold_config, backend)
        row.update(policy_type=result["predicted_type"], candidate_score=result["candidate_score"])

    for name, rows in (("validation", validation), ("test", test[:len(parts["test"])])):
        with (type_checkpoint.parent / f"{name}_predictions.csv").open(newline="", encoding="utf-8") as handle:
            baseline = {row["object_id"]: row["predicted_type"] for row in csv.DictReader(handle)}
        if (len(baseline) != len(rows)
                or any(baseline[row["object_id"]] != row["baseline_type"] for row in rows)):
            raise ValueError(f"Fresh forced predictions differ from saved {name} predictions")

    anomaly_checkpoint = Path(config.get("app_checkpoint", config["checkpoint"]))
    if not anomaly_checkpoint.is_absolute():
        anomaly_checkpoint = PROJECT / anomaly_checkpoint
    anomaly_threshold = json.loads((anomaly_checkpoint.parent / "training.json").read_text(encoding="utf-8"))["threshold"]
    anomaly = new_model({**config, "checkpoint": str(anomaly_checkpoint)}, checkpoint=True).eval()
    for sample, row in zip(test_samples, test):
        with Image.open(sample.image) as handle:
            image = handle.convert("RGB")
        score, _, _, _ = infer(anomaly, image, config)
        detected = score >= anomaly_threshold
        row.update(anomaly_score=score, anomaly_detected=detected,
                   baseline_pipeline_type=row["baseline_type"] if detected else "normal",
                   policy_pipeline_type=row["policy_type"] if detected else "normal")

    known_test = test[:len(parts["test"])]
    output_types = [*classifier.classes, UNKNOWN_TYPE]
    type_times = [row["type_ms"] for row in test]
    report = {
        "backend": backend, "type_checkpoint_sha256": sha256(type_checkpoint),
        "type_split_sha256": sha256(split_path), "anomaly_checkpoint_sha256": sha256(anomaly_checkpoint),
        "anomaly_threshold": anomaly_threshold, "type_threshold": threshold,
        "validation_target_coverage": args.target_coverage,
        "validation": summarize(validation, classifier.classes, "policy_type"),
        "known_test": {key: summarize(known_test, classifier.classes, key) for key in ("baseline_type", "policy_type")},
        "combined_test": {key: summarize(test, output_types, key) for key in ("baseline_type", "policy_type")},
        "anomaly_gate": {"known_detected": sum(row["anomaly_detected"] for row in known_test),
                         "unknown_detected": sum(row["anomaly_detected"] for row in test[len(known_test):]),
                         "known_total": len(known_test), "unknown_total": len(unknown),
                         "baseline_correct_types": sum(row["baseline_pipeline_type"] == row["evaluation_type"] for row in test),
                         "policy_correct_types": sum(row["policy_pipeline_type"] == row["evaluation_type"] for row in test)},
        "unknown_cases": test[len(known_test):],
        "type_latency_ms": {"device": config["device"],
                            "gpu": torch.cuda.get_device_name() if config["device"].startswith("cuda") else None,
                            "images": len(test), "median": float(np.median(type_times)),
                            "p95": float(np.percentile(type_times, 95))},
        "scope": "Exploratory previously inspected C1 split; unsupported examples are a case check, not a generalization estimate."
    }
    output = args.output or PROJECT / "outputs/experiments/unknown_types" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("validation", validation), ("test", test)):
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({**row, "class_scores": json.dumps(row["class_scores"])} for row in rows)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "threshold": threshold, "unknown_cases": report["unknown_cases"]}, indent=2))


if __name__ == "__main__":
    main()
