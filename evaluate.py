"""Evaluate one saved checkpoint on the configured, labelled test split.

The checkpoint and its sibling training.json must belong to the same run.
This command does not train, tune a threshold, or call an external LLM.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(PROJECT / "model-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import precision_recall_curve, roc_curve

from prototype import infer, load_config, load_samples, new_model, save_visuals, score_samples


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_curves(rows: list[dict], output: Path) -> None:
    labels = [int(row["true_label"]) for row in rows]
    if set(labels) != {0, 1}:
        return
    scores = [float(row["score"]) for row in rows]
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    prevalence = sum(labels) / len(labels)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, label="Model")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Image-level ROC")
    axes[1].plot(recall, precision, label="Model")
    axes[1].axhline(prevalence, linestyle="--", color="gray", label=f"Positive fraction: {prevalence:.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Image-level precision-recall")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "image_roc_pr.png", dpi=160)
    plt.close(fig)


def write_class_summary(rows: list[dict], output: Path) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["anomaly_class"]].append(row)
    with (output / "class_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["anomaly_class", "images", "predicted_anomalous", "predicted_normal"])
        writer.writeheader()
        for name, items in sorted(groups.items()):
            anomalous = sum(row["predicted_label"] == "anomalous" for row in items)
            writer.writerow({"anomaly_class": name, "images": len(items),
                             "predicted_anomalous": anomalous, "predicted_normal": len(items) - anomalous})


def plot_decisions(rows: list[dict], threshold: float, output: Path) -> None:
    counts = [[0, 0], [0, 0]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, name in ((0, "Normal"), (1, "Anomalous")):
        values = [float(row["score"]) for row in rows if int(row["true_label"]) == label]
        axes[0].hist(values, bins=20, range=(0, 1), histtype="step", linewidth=2, label=f"{name} (n={len(values)})")
    axes[0].axvline(threshold, color="black", linestyle="--", label=f"Threshold {threshold:.4f}")
    axes[0].set(xlabel="Image anomaly score", ylabel="Number of images", title="Scores and decision threshold")
    axes[0].legend()
    for row in rows:
        counts[int(row["true_label"])][int(row["predicted_label"] == "anomalous")] += 1
    axes[1].imshow(counts, cmap="Blues")
    axes[1].set(xticks=[0, 1], xticklabels=["Normal", "Anomalous"],
                yticks=[0, 1], yticklabels=["Normal", "Anomalous"],
                xlabel="Predicted", ylabel="Ground truth", title="Image-level confusion matrix")
    for y in range(2):
        for x in range(2):
            axes[1].text(x, y, str(counts[y][x]), ha="center", va="center",
                         color="white" if counts[y][x] > max(map(max, counts)) / 2 else "black")
    fig.tight_layout()
    fig.savefig(output / "score_and_confusion.png", dpi=160)
    plt.close(fig)


def plot_loss(history: list, output: Path) -> None:
    points = [(item["epoch"], item["mean_loss"]) for item in history
              if "epoch" in item and "mean_loss" in item]
    if not points:
        return
    epochs, losses = zip(*points)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, losses, marker=".")
    ax.set(xlabel="Epoch", ylabel="Mean training loss", title="Training loss from checkpoint manifest")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "training_loss.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config.json")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint path; defaults to app_checkpoint")
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are rejected")
    parser.add_argument("--max-per-class", type=int, help="Small diagnostic subset, not a performance estimate")
    parser.add_argument("--no-pixel-metrics", action="store_true", help="Skip memory-intensive pixel metrics")
    parser.add_argument("--visuals-per-class", type=int, default=1, help="Examples per ground-truth class")
    args = parser.parse_args()
    if args.max_per_class is not None and args.max_per_class < 1:
        parser.error("--max-per-class must be positive")
    if args.visuals_per_class < 0:
        parser.error("--visuals-per-class cannot be negative")
    config_path = args.config.resolve()
    config = load_config(config_path)
    checkpoint = args.checkpoint or Path(config.get("app_checkpoint", config["checkpoint"]))
    checkpoint = checkpoint if checkpoint.is_absolute() else PROJECT / checkpoint
    checkpoint = checkpoint.resolve()
    manifest_path = checkpoint.parent / "training.json"
    split_path = Path(config["split_json"])
    for path in (checkpoint, manifest_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required existing file: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    threshold = float(manifest["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Checkpoint threshold must be finite and between 0 and 1")
    samples = load_samples(config)["test"]
    if args.max_per_class is not None:
        samples = [sample for label in (0, 1)
                   for sample in [s for s in samples if s.label == label][:args.max_per_class]]
    if not samples:
        raise ValueError("No test samples selected")
    run_name = datetime.now().strftime("evaluation_%Y%m%d_%H%M%S_%f")
    output = (args.output or (PROJECT / "outputs" / "evaluations" / run_name)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    run_config = dict(config, checkpoint=str(checkpoint), output_dir=str(checkpoint.parent),
                      pixel_metrics=config["pixel_metrics"] and not args.no_pixel_metrics)
    metadata = {"status": "running", "scope": "diagnostic_subset" if args.max_per_class else "configured_test_split",
                "split_mode": config.get("split_mode"), "split_path": str(split_path),
                "split_sha256": sha256(split_path), "config_path": str(config_path),
                "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                "threshold_manifest": str(manifest_path), "threshold_manifest_sha256": sha256(manifest_path),
                "threshold": threshold, "image_size": config["image_size"], "device": config["device"],
                "selected_images": len(samples), "pixel_metrics": run_config["pixel_metrics"],
                "interpretation": "predicted anomalous fraction is not a measured production defect rate"}
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    model = new_model(run_config, checkpoint=True).eval()
    metrics = score_samples(model, samples, run_config, output / "test_results.csv")
    with (output / "test_results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    plot_curves(rows, output)
    plot_decisions(rows, threshold, output)
    plot_loss(manifest.get("history", []), output)
    write_class_summary(rows, output)
    example_records = []
    for label in (0, 1):
        examples = [sample for sample in samples if sample.label == label][:args.visuals_per_class]
        for index, sample in enumerate(examples, start=1):
            with Image.open(sample.image) as handle:
                image = handle.convert("RGB")
            score, heatmap, _, _ = infer(model, image, run_config)
            relative_dir = Path("examples") / f"label_{label}_{index}"
            save_visuals(image, heatmap, output / relative_dir)
            example_records.append({"image_path": str(sample.image), "true_label": label,
                                    "anomaly_class": sample.anomaly_class,
                                    "score": score, "directory": relative_dir.as_posix()})
    (output / "examples.json").write_text(json.dumps(example_records, indent=2), encoding="utf-8")
    metadata["status"] = "completed"
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "scope": metadata["scope"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
