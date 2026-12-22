"""Continue the live checkpoint on normal ramp images and evaluate a local pilot."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prototype import ImageDataset, Sample, device_for, infer, load_config, new_model, official_training_loss


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_order(path):
    if path.stem.isdecimal():
        return 0, int(path.stem)
    return 1, path.name


def score_images(model, paths, config):
    model.eval()
    scores = []
    for path in paths:
        with Image.open(path) as image:
            score, _, _, _ = infer(model, image, config)
        scores.append(score)
    return np.array(scores)


def metrics(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New experiment output directory")
    args = parser.parse_args()
    data = ROOT / "outputs" / "kapak_veri"
    config = load_config(ROOT / "config.json")
    source = ROOT / config["app_checkpoint"]
    source_manifest = source.with_name("training.json")
    original_hashes = {path.name: digest(path) for path in (source, source_manifest)}
    original_threshold = float(json.loads(source_manifest.read_text(encoding="utf-8"))["threshold"])
    config.update(checkpoint=str(source), epochs=1)

    normal = sorted((data / "saglam").glob("*.jpg"), key=image_order)
    defects = sorted((data / "kusurlu").glob("*.jpg"), key=image_order)
    image_hashes = {path: digest(path) for path in normal + defects}
    if len(set(image_hashes.values())) != len(image_hashes):
        raise ValueError("Resolve exact duplicate files before splitting.")
    # The operator identified these two shots as the same physical cap.
    normal.remove(data / "saglam" / "058.jpg")
    train_end, calibration_end = len(normal) * 3 // 5, len(normal) * 4 // 5
    train = normal[:train_end]
    calibration = normal[train_end:calibration_end]
    test_normal = normal[calibration_end:]
    test = test_normal + defects
    labels = np.array([0] * len(test_normal) + [1] * len(defects))
    score_paths = calibration + test
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    splits = [
        (name, label, path)
        for name, label, paths in (
            ("train", 0, train), ("calibration", 0, calibration), ("test", 0, test_normal),
            ("test", 1, defects), ("excluded_repeat", 0, [data / "saglam" / "058.jpg"]),
        )
        for path in paths
    ]
    with (output / "split.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "label", "image_path", "sha256"))
        for split, label, path in splits:
            writer.writerow((split, label, path.relative_to(data).as_posix(), image_hashes[path]))

    torch.hub.set_dir(str(ROOT / "model-cache" / "hub"))
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    model = new_model(config, checkpoint=True)
    print(f"Training {len(train)} normal images; calibrating on {len(calibration)} normals; "
          f"testing on {len(test_normal)} normals and {len(defects)} defects.", flush=True)
    baseline = score_images(model, score_paths, config)

    samples = [Sample(path, None, 0, "OK", path.stem, "ramp", "train") for path in train]
    loader = DataLoader(ImageDataset(samples, config["image_size"]), batch_size=config["batch_size"], shuffle=True)
    optimizer, _ = model.get_optimizers()
    for group in optimizer.param_groups:
        group["lr"] *= 0.1
    losses = []
    model.train()
    for images, _ in loader:
        optimizer.zero_grad()
        loss = official_training_loss(model, images.to(device_for(config)))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        losses.append(loss.detach().item())
    print(f"Completed {len(losses)} batches, mean loss {np.mean(losses):.6f}.", flush=True)
    adapted = score_images(model, score_paths, config)

    model.save_model(output)
    count = len(calibration)
    quantile = config["normal_false_positive_quantile"]
    baseline_threshold = float(np.quantile(baseline[:count], quantile))
    adapted_threshold = float(np.quantile(adapted[:count], quantile))
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "image_path", "label", "baseline_score", "adapted_score"))
        for index, (path, before, after) in enumerate(zip(score_paths, baseline, adapted)):
            label = 0 if index < count else int(labels[index - count])
            writer.writerow(("calibration" if index < count else "test",
                             path.relative_to(data).as_posix(), label, before, after))

    if original_hashes != {path.name: digest(path) for path in (source, source_manifest)}:
        raise RuntimeError("Source checkpoint or threshold file changed during the run.")
    results = {
        "source_checkpoint": source.relative_to(ROOT).as_posix(),
        "source_sha256": original_hashes,
        "counts": {"train_normal": len(train), "calibration_normal": count,
                   "test_normal": len(test_normal), "test_defect": len(defects), "excluded_repeat": 1},
        "epoch": 1, "batches": len(losses), "mean_training_loss": float(np.mean(losses)),
        "learning_rates": [group["lr"] for group in optimizer.param_groups],
        "quantile": quantile, "threshold": adapted_threshold,
        "baseline_original_threshold": metrics(labels, baseline[count:], original_threshold),
        "baseline_calibrated": metrics(labels, baseline[count:], baseline_threshold),
        "adapted_calibrated": metrics(labels, adapted[count:], adapted_threshold),
        "split_limitation": "Image-level chronological normal split. Physical cap IDs are unavailable.",
    }
    (output / "training.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
