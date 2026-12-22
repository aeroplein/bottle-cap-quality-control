"""Real-IAD bottle_cap adapter for the official SuperSimpleNet implementation.

The model architecture and feature-space anomaly generator live in
official-SuperSimpleNet/model/. This file handles only data, training orchestration,
measurement, and reporting.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "official-SuperSimpleNet"))
from common.loss import focal_loss  # noqa: E402
from model.supersimplenet import SuperSimpleNet  # noqa: E402


@dataclass(frozen=True)
class Sample:
    image: Path
    mask: Path | None
    label: int
    anomaly_class: str
    object_id: str
    view: str
    split: str


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    config["data_root"] = os.path.expandvars(config["data_root"])
    for key in ("checkpoint", "output_dir", "split_json"):
        p = Path(config[key])
        config[key] = str(p if p.is_absolute() else PROJECT / p)
    return config


def device_for(config: dict) -> torch.device:
    device = config["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose cpu in config.json explicitly")
    return torch.device(device)


def split_payload(config: dict) -> dict:
    path = Path(config["split_json"])
    if config.get("split_mode") == "local_pilot" and not path.is_file():
        create_local_pilot_split(config, path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith("/" + config["category"] + ".json")]
            names = [n for n in names if "realiad_jsons/" in n.replace("\\", "/") and "_sv" not in n and "fuiad" not in n]
            if len(names) != 1:
                raise ValueError(f"Expected one base multi-view split; found {names}")
            return json.loads(archive.read(names[0]))
    return json.loads(path.read_text(encoding="utf-8"))


def create_local_pilot_split(config: dict, output: Path) -> None:
    """Freeze an object-disjoint C1 pilot; only mask-confirmed NG is positive."""
    root = Path(config["data_root"])
    view = config["view"]
    if view != "C1":
        raise ValueError("The current local pilot is defined only for the inspected C1 top view")
    normals = sorted((root / "OK").glob(f"*/*_{view}_*.jpg"))
    ng_images = sorted((root / "NG").glob(f"*/*/*_{view}_*.jpg"))
    confirmed = [image for image in ng_images if image.with_suffix(".png").is_file()]
    if not normals or not confirmed:
        raise ValueError("Need normal C1 images and mask-confirmed anomalous C1 images")
    rng = random.Random(config["seed"])
    normal_groups = sorted({str(image.parent.relative_to(root)) for image in normals})
    rng.shuffle(normal_groups)
    n_test = max(1, round(len(normal_groups) * 0.2))
    test_groups = set(normal_groups[:n_test])

    def record(image: Path, anomaly_class: str, mask: Path | None):
        return {"image_path": image.relative_to(root).as_posix(),
                "mask_path": mask.relative_to(root).as_posix() if mask else "",
                "anomaly_class": anomaly_class}

    train = [record(image, "OK", None) for image in normals
             if str(image.parent.relative_to(root)) not in test_groups]
    test = [record(image, "OK", None) for image in normals
            if str(image.parent.relative_to(root)) in test_groups]
    test += [record(image, image.parent.parent.name, image.with_suffix(".png"))
             for image in confirmed]
    payload = {"origin": "local_C1_pilot_not_official_Real-IAD_split",
               "seed": config["seed"], "view": view,
               "selection": "OK normal; NG positive only when same-stem PNG mask exists; other NG excluded",
               "train": train, "test": test,
               "excluded_unmasked_NG_C1": len(ng_images) - len(confirmed)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_data_path(root: Path, category: str, value: str) -> Path:
    rel = Path(value.replace("\\", "/"))
    parts = rel.parts
    if category in parts:
        rel = Path(*parts[parts.index(category) + 1:])
    result = (root / rel).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes data_root: {value}")
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def load_samples(config: dict) -> dict[str, list[Sample]]:
    payload = split_payload(config)
    root = Path(config["data_root"])
    if not root.is_dir():
        raise FileNotFoundError(root)
    result = {}
    for split in ("train", "test"):
        if split not in payload or not isinstance(payload[split], list):
            raise ValueError(f"Official JSON lacks {split} list")
        result[split] = []
        for item in payload[split]:
            image = resolve_data_path(root, config["category"], item["image_path"])
            anomaly_class = item["anomaly_class"]
            label = int(anomaly_class != "OK")
            mask_value = item.get("mask_path") or ""
            mask = resolve_data_path(root, config["category"], mask_value) if mask_value else None
            if label == 0 and mask is not None:
                raise ValueError(f"Normal image unexpectedly has mask: {image}")
            relative = image.relative_to(root)
            object_id = str(relative.parent).replace("\\", "/")
            view = next((part for part in image.stem.split("_") if part.startswith("C") and part[1:].isdigit()), "unknown")
            result[split].append(Sample(image, mask, label, anomaly_class, object_id, view, split))
    train_objects = {s.object_id for s in result["train"]}
    test_objects = {s.object_id for s in result["test"]}
    overlap = train_objects & test_objects
    if overlap:
        raise ValueError(f"Physical objects cross train/test split: {sorted(overlap)[:8]}")
    chosen_view = config.get("view")
    if chosen_view:
        for split in ("train", "test"):
            result[split] = [sample for sample in result[split] if sample.view == chosen_view]
            if not result[split]:
                raise ValueError(f"No {chosen_view} images in official {split} split")
    return result


def train_validation_split(samples: list[Sample], config: dict):
    normal = [s for s in samples if s.label == 0]
    groups = sorted({s.object_id for s in normal})
    if len(groups) < 10:
        raise ValueError("Too few normal training objects for object-disjoint validation")
    random.Random(config["seed"]).shuffle(groups)
    n_val = max(1, round(len(groups) * config["validation_fraction"]))
    val_groups = set(groups[:n_val])
    return ([s for s in normal if s.object_id not in val_groups],
            [s for s in normal if s.object_id in val_groups])


def report_data(config: dict, samples: dict[str, list[Sample]]) -> dict:
    train, val = train_validation_split(samples["train"], config)
    result = {}
    for name, rows in (("pilot_train_before_validation", samples["train"]), ("pilot_train_normal", train),
                       ("pilot_validation_normal", val), ("pilot_test", samples["test"])):
        result[name] = {
            "images": len(rows), "objects": len({s.object_id for s in rows}),
            "normal": sum(s.label == 0 for s in rows),
            "anomalous": sum(s.label == 1 for s in rows),
            "with_mask": sum(s.mask is not None for s in rows),
            "anomaly_classes": dict(Counter(s.anomaly_class for s in rows)),
            "views": dict(Counter(s.view for s in rows)),
        }
    return result


class ImageDataset(Dataset):
    def __init__(self, samples: list[Sample], size: int):
        self.samples = samples
        self.size = size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample.image) as original:
            image = original.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(image), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return tensor, index


def model_config(config: dict) -> dict:
    return {
        "backbone": "wide_resnet50_2", "layers": ["layer2", "layer3"],
        "patch_size": 3, "noise": True, "perlin": True,
        "no_anomaly": "empty", "bad": True, "overlap": True,
        "adapt_cls_feat": False, "noise_std": 0.015,
        "perlin_thr": 0.2, "epochs": config["epochs"],
        "seg_lr": 0.0002, "dec_lr": 0.0002, "adapt_lr": 0.0001,
        "gamma": 0.4, "stop_grad": True,
    }


def new_model(config: dict, checkpoint: bool = False) -> SuperSimpleNet:
    model = SuperSimpleNet((config["image_size"], config["image_size"]), model_config(config))
    if checkpoint:
        path = Path(config["checkpoint"])
        if not path.is_file():
            raise FileNotFoundError(path)
        model.load_model(path)
    return model.to(device_for(config))


def official_training_loss(model, images):
    batch = images.shape[0]
    mask = torch.zeros((batch, 1, model.fh, model.fw), device=images.device)
    label = torch.zeros(batch, device=images.device)
    anomaly_map, score, mask, label = model(images, mask, label)
    seg_focal = focal_loss(torch.sigmoid(anomaly_map), mask, reduction=None)
    seg_l1 = torch.zeros_like(anomaly_map)
    seg_l1[mask == 0] = torch.clamp(anomaly_map[mask == 0] + 0.5, min=0)
    seg_l1[mask > 0] = torch.clamp(-anomaly_map[mask > 0] + 0.5, min=0)
    good = seg_l1[mask == 0]
    bad = seg_l1[mask > 0]
    seg_loss = good.mean() + (bad.mean() if bad.numel() else 0) + seg_focal.mean()
    return seg_loss + focal_loss(torch.sigmoid(score), label)


def train_model(config: dict, samples: dict[str, list[Sample]], smoke: bool):
    train, val = train_validation_split(samples["train"], config)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    model = new_model(config)
    optimizer, scheduler = model.get_optimizers()
    loader = DataLoader(ImageDataset(train, config["image_size"]), batch_size=config["batch_size"],
                        shuffle=True, num_workers=0)
    epochs = 1 if smoke else config["epochs"]
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch_no, (images, _) in enumerate(loader):
            images = images.to(device_for(config))
            optimizer.zero_grad()
            loss = official_training_loss(model, images)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if smoke and batch_no == 1:
                break
        scheduler.step()
        history.append({"epoch": epoch + 1, "mean_loss": float(np.mean(losses)), "batches": len(losses)})
        print(json.dumps(history[-1]))
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if smoke:
        (output / "smoke.json").write_text(json.dumps({"status": "smoke_only", "history": history}, indent=2))
        return
    model.save_model(Path(config["checkpoint"]).parent)
    saved = Path(config["checkpoint"]).parent / "weights.pt"
    if saved != Path(config["checkpoint"]):
        raise ValueError("checkpoint must end in weights.pt for the official save_model method")
    scores = score_samples(model, val, config, output / "validation.csv", metrics=False)
    threshold = float(np.quantile(scores, config["normal_false_positive_quantile"]))
    manifest = {"threshold": threshold, "method": "normal training objects held out before training",
                "quantile": config["normal_false_positive_quantile"],
                "validation_images": len(val), "validation_objects": len({s.object_id for s in val}),
                "epochs": epochs, "history": history}
    (output / "training.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def infer(model, image: Image.Image, config: dict):
    device = device_for(config)
    start = time.perf_counter()
    resized = image.convert("RGB").resize((config["image_size"], config["image_size"]), Image.Resampling.BILINEAR)
    tensor = TF.normalize(TF.to_tensor(resized), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0).to(device)
    sync(device)
    model_start = time.perf_counter()
    with torch.inference_mode():
        anomaly_map, score = model(tensor)
    sync(device)
    model_ms = (time.perf_counter() - model_start) * 1000
    score_value = float(torch.sigmoid(score)[0].cpu())
    heatmap = torch.sigmoid(anomaly_map)[0, 0].cpu().numpy()
    total_ms = (time.perf_counter() - start) * 1000
    return score_value, heatmap, model_ms, total_ms


def score_samples(model, samples, config, csv_path: Path, metrics: bool = True):
    model.eval()
    device = device_for(config)
    blank = Image.new("RGB", (config["image_size"], config["image_size"]))
    for _ in range(config["warmup_runs"]):
        infer(model, blank, config)
    threshold = None
    manifest = Path(config["output_dir"]) / "training.json"
    if manifest.is_file():
        threshold = json.loads(manifest.read_text(encoding="utf-8"))["threshold"]
    rows, scores, labels = [], [], []
    pixel_scores, pixel_labels = [], []
    for sample in samples:
        with Image.open(sample.image) as handle:
            image = handle.convert("RGB")
        score, heatmap, model_ms, total_ms = infer(model, image, config)
        prediction = "uncalibrated" if threshold is None else ("anomalous" if score >= threshold else "normal")
        rows.append({"image_path": str(sample.image), "object_id": sample.object_id,
                     "view": sample.view, "true_label": sample.label,
                     "anomaly_class": sample.anomaly_class, "score": score,
                     "predicted_label": prediction, "model_ms": model_ms, "total_ms": total_ms})
        scores.append(score)
        labels.append(sample.label)
        if metrics and config["pixel_metrics"] and (sample.mask is not None or sample.label == 0):
            if sample.mask is None:
                gt = np.zeros_like(heatmap, dtype=np.uint8)
            else:
                with Image.open(sample.mask) as handle:
                    gt = np.asarray(handle.convert("L").resize(heatmap.shape[::-1], Image.Resampling.NEAREST)) > 0
            pixel_scores.append(heatmap.ravel().astype(np.float32))
            pixel_labels.append(gt.ravel().astype(np.uint8))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not metrics:
        return scores
    result = {"device": str(device), "batch_size": 1, "images": len(rows),
              "normal": labels.count(0), "anomalous": labels.count(1),
              "threshold": threshold, "mean_model_ms": float(np.mean([r["model_ms"] for r in rows])),
              "mean_total_ms": float(np.mean([r["total_ms"] for r in rows]))}
    if len(set(labels)) == 2:
        result["image_auroc"] = float(roc_auc_score(labels, scores))
        result["image_average_precision"] = float(average_precision_score(labels, scores))
    if threshold is not None:
        predicted = [int(s >= threshold) for s in scores]
        result.update({"precision": float(precision_score(labels, predicted, zero_division=0)),
                       "recall": float(recall_score(labels, predicted, zero_division=0)),
                       "f1": float(f1_score(labels, predicted, zero_division=0)),
                       "confusion_matrix_tn_fp_fn_tp": confusion_matrix(labels, predicted, labels=[0, 1]).ravel().tolist(),
                       "predicted_anomalous_fraction": float(np.mean(predicted))})
        for filename, actual, guessed in (("false_positives.csv", 0, 1),
                                          ("false_negatives.csv", 1, 0)):
            errors = [r for r, y, p in zip(rows, labels, predicted) if y == actual and p == guessed]
            with (csv_path.parent / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(errors)
    if pixel_scores:
        gt = np.concatenate(pixel_labels)
        if len(np.unique(gt)) == 2:
            pixels = np.concatenate(pixel_scores)
            result[f"pixel_auroc_resized_{config['image_size']}"] = float(roc_auc_score(gt, pixels))
            result[f"pixel_average_precision_resized_{config['image_size']}"] = float(average_precision_score(gt, pixels))
            result["pixel_anomalous_fraction"] = float(np.mean(gt))
            result["pixel_evaluated_images"] = len(pixel_scores)
    (csv_path.parent / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def render_visuals(image: Image.Image, heatmap: np.ndarray):
    original = image.convert("RGB")
    heat = Image.fromarray((np.clip(heatmap, 0, 1) * 255).astype(np.uint8)).resize(original.size, Image.Resampling.BILINEAR)
    red = Image.new("RGB", original.size, (255, 0, 0))
    # Display contrast only: highlight the highest local scores without changing
    # raw heatmap values, classifier scores, masks, thresholds, or metrics.
    low, high = np.quantile(heatmap, [0.90, 0.99])
    if high <= low:
        relative = np.zeros_like(heatmap, dtype=np.float32)
    else:
        relative = np.clip((heatmap - low) / (high - low), 0, 1).astype(np.float32)
    relative_image = Image.fromarray(relative, mode="F").resize(original.size, Image.Resampling.BILINEAR)
    alpha = Image.fromarray((np.asarray(relative_image) * 150).astype(np.uint8), mode="L")
    overlay = Image.composite(red, original, alpha)
    return heat, overlay


def save_visuals(image: Image.Image, heatmap: np.ndarray, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    original = image.convert("RGB")
    heat, overlay = render_visuals(original, heatmap)
    original.save(directory / "original.png")
    heat.save(directory / "heatmap.png")
    overlay.save(directory / "overlay.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["data", "smoke", "train", "evaluate", "predict"])
    parser.add_argument("--config", type=Path, default=PROJECT / "config.json")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image")
        model = new_model(config, checkpoint=True).eval()
        with Image.open(args.image) as handle:
            image = handle.convert("RGB")
        score, heat, model_ms, total_ms = infer(model, image, config)
        output = Path(config["output_dir"]) / "prediction"
        save_visuals(image, heat, output)
        manifest = Path(config["output_dir"]) / "training.json"
        threshold = json.loads(manifest.read_text())["threshold"] if manifest.is_file() else None
        result = {"score": score, "threshold": threshold,
                  "prediction": None if threshold is None else ("anomalous" if score >= threshold else "normal"),
                  "model_ms": model_ms, "total_ms": total_ms,
                  "device": config["device"], "batch_size": 1}
        from defect_types import predict_defect_type
        result["defect_type"] = predict_defect_type(image, result["prediction"], config)
        (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    samples = load_samples(config)
    if args.command == "data":
        print(json.dumps(report_data(config, samples), indent=2))
    elif args.command in ("smoke", "train"):
        train_model(config, samples, smoke=args.command == "smoke")
    else:
        model = new_model(config, checkpoint=True)
        print(json.dumps(score_samples(model, samples["test"], config,
                                       Path(config["output_dir"]) / "test_results.csv"), indent=2))


if __name__ == "__main__":
    main()
