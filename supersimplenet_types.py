"""Project-specific multiclass adaptation of the official SuperSimpleNet.

Preserves FeatureExtractor, FeatureAdaptor and Discriminator (seg + dec_head),
replaces binary fc_score by K logits. Supervision: real masks + real type labels.
Synthetic anomalies have no real defect-type label and are disabled here.
The original binary anomaly detector and official sources remain unchanged.
"""

import argparse
import csv
import json
import os
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(PROJECT / "model-cache"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from defect_types import apply_type_threshold, evaluate_features, sha256
from prototype import Sample, device_for, load_config, load_samples, model_config
from model.supersimplenet import SuperSimpleNet
from common.loss import focal_loss

MODEL_KIND = "supersimplenet_multiclass_v1"
PREPROCESS = "cap_foreground_black_square_crop_margin004_v1"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def prepare_cap(image: Image.Image, mask: Image.Image | None = None):
    """RGB-only foreground/crop; ground truth never determines input geometry."""
    image = image.convert("RGB")
    pixels = np.asarray(image).copy()
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    contours, _ = cv2.findContours((gray > 20).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Cap foreground could not be found")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < gray.size * 0.01:
        raise ValueError("Cap foreground is too small")
    keep = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(keep, [contour], -1, 1, -1)
    radius = max(1, round(max(image.size) * 3 / 256))
    keep = cv2.dilate(keep, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0
    pixels[~keep] = 0
    x, y, width, height = cv2.boundingRect(contour)
    side = max(width, height)
    side = int(np.ceil(side * 1.08))  # fixed 4% margin on each side
    cx, cy = x + width / 2, y + height / 2
    left, top = int(np.floor(cx - side / 2)), int(np.floor(cy - side / 2))
    box = (left, top, left + side, top + side)
    result = Image.fromarray(pixels).crop(box)
    cropped_mask = None
    if mask is not None:
        mask = mask.convert("L")
        if mask.size != image.size:
            raise ValueError("Image/mask dimensions differ")
        actual = np.asarray(mask) > 0
        if (actual & ~keep).any():
            raise ValueError("RGB-derived foreground excludes labelled defect pixels")
        cropped_mask = mask.crop(box)
        if np.count_nonzero(np.asarray(cropped_mask)) != np.count_nonzero(actual):
            raise ValueError("RGB-derived crop excludes labelled defect pixels")
    return result, cropped_mask


def image_tensor(image, size):
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    return TF.normalize(TF.to_tensor(resized), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class TypeDataset(Dataset):
    def __init__(self, samples, classes, size, mask_size, augment=False):
        self.samples, self.classes, self.size, self.mask_size = samples, classes, size, mask_size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample.image) as handle:
            image = handle.convert("RGB")
        if sample.mask is None:
            raise ValueError(f"Real mask required for supervised type training: {sample.image}")
        with Image.open(sample.mask) as handle:
            mask = handle.convert("L")
        image, mask = prepare_cap(image, mask)
        if self.augment and random.random() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        if self.augment and random.random() < 0.5:
            image, mask = TF.vflip(image), TF.vflip(mask)
        # Max pooling preserves tiny positive masks when reducing resolution.
        target = F.adaptive_max_pool2d((TF.to_tensor(mask) > 0).float().unsqueeze(0), self.mask_size)[0]
        return image_tensor(image, self.size), target, self.classes.index(sample.anomaly_class)


class SuperSimpleNetTypes(SuperSimpleNet):
    def __init__(self, config, classes):
        if len(classes) < 2:
            raise ValueError("At least two defect types required")
        settings = dict(model_config(config), noise=False, stop_grad=False)
        super().__init__((config["image_size"], config["image_size"]), settings)
        self.discriminator.fc_score = nn.Linear(self.discriminator.fc_score.in_features, len(classes))
        nn.init.xavier_normal_(self.discriminator.fc_score.weight)
        nn.init.zeros_(self.discriminator.fc_score.bias)
        self.classes = list(classes)

    def forward(self, images):
        # Official feature/adaptor/segmentation/detection architecture. No synthetic
        # type assignment and no binary score sigmoid in the multiclass branch.
        features = self.feature_extractor(images)
        adapted = self.feature_adaptor(features)
        return self.discriminator(adapted, features)


def supervised_loss(anomaly_map, logits, masks, labels, class_weights):
    # The official supervised segmentation terms, plus multiclass cross entropy.
    with torch.autocast(device_type=logits.device.type, enabled=False):
        anomaly_map, logits, masks = anomaly_map.float(), logits.float(), masks.float()
        normal = F.relu(anomaly_map + 0.5)[masks == 0]
        defect = F.relu(-anomaly_map + 0.5)[masks > 0]
        zero = anomaly_map.sum() * 0
        seg = (normal.mean() if normal.numel() else zero) + (defect.mean() if defect.numel() else zero)
        seg = seg + focal_loss(torch.sigmoid(anomaly_map), masks)
        classification = F.cross_entropy(logits, labels, weight=class_weights)
    return seg + classification, seg, classification


def type_model_path(config):
    path = Path(config.get("supersimplenet_type_model", "outputs/supersimplenet_types/model.pt"))
    return path if path.is_absolute() else PROJECT / path


class SuperSimpleNetTypeClassifier:
    def __init__(self, path, config):
        self.manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if self.manifest.get("status") != "completed" or self.manifest.get("model_kind") != MODEL_KIND:
            raise ValueError("Completed SuperSimpleNet type model required")
        if self.manifest["preprocessing"] != PREPROCESS or self.manifest["image_size"] != config["image_size"]:
            raise ValueError("SuperSimpleNet type preprocessing/image size mismatch")
        if sha256(path) != self.manifest["model_sha256"]:
            raise ValueError("SuperSimpleNet type model/manifest hash mismatch")
        self.classes = self.manifest["classes"]
        self.model = SuperSimpleNetTypes(dict(config, epochs=self.manifest["max_epochs"]), self.classes)
        incompatible = self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
        if incompatible.unexpected_keys or any(not key.startswith("feature_extractor.") for key in incompatible.missing_keys):
            raise ValueError("SuperSimpleNet type task weights are incomplete")
        self.model.to(device_for(config)).eval()

    def predict(self, image, config):
        started = time.perf_counter()
        prepared, _ = prepare_cap(image)
        tensor = image_tensor(prepared, config["image_size"]).unsqueeze(0).to(device_for(config))
        with torch.inference_mode():
            _, logits = self.model(tensor)
            probabilities = logits.float().softmax(dim=1)[0].cpu().tolist()
        result = {"status": "predicted", "model_kind": MODEL_KIND,
                "predicted_type": self.classes[int(np.argmax(probabilities))],
                "class_scores": dict(zip(self.classes, probabilities)),
                "unsupported_types": sorted(self.manifest["unsupported_types"]),
                "scope": "exploratory_known_defect_types",
                "score_note": "Softmax scores are not calibrated confidence; no unknown-class rejection"}
        result = apply_type_threshold(result, config, "supersimplenet")
        result["total_ms"] = (time.perf_counter() - started) * 1000
        return result


def load_type_partitions(config, source):
    manifest = json.loads((source / "model.json").read_text(encoding="utf-8"))
    if sha256(source / "split.json") != manifest["split_sha256"]:
        raise ValueError("Frozen type split hash mismatch")
    split = json.loads((source / "split.json").read_text(encoding="utf-8"))
    samples = load_samples(config)
    lookup = {str(s.image.resolve()): s for rows in samples.values() for s in rows}
    partitions = {}
    for name, rows in split.items():
        partitions[name] = []
        for row in rows:
            sample = lookup[str(Path(row["image"]).resolve())]
            if sample.anomaly_class != row["type"] or sample.object_id != row["object_id"]:
                raise ValueError("Frozen type record does not match source data")
            partitions[name].append(sample)
    groups = {name: {s.object_id for s in rows} for name, rows in partitions.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if groups[a] & groups[b]:
            raise ValueError(f"Objects overlap between {a}/{b}")
    return split, partitions, manifest


def predict_rows(model, samples, config, classes):
    model.eval()
    loader = DataLoader(TypeDataset(samples, classes, config["image_size"], (model.fh, model.fw)),
                        batch_size=config["batch_size"], num_workers=0)
    predictions, ce_sum = [], 0.0
    with torch.inference_mode():
        for images, _, labels in loader:
            _, logits = model(images.to(device_for(config)))
            ce_sum += float(F.cross_entropy(logits.float(), labels.to(logits.device), reduction="sum").cpu())
            predictions.extend(classes[index] for index in logits.argmax(dim=1).cpu().tolist())
    metrics = evaluate_features([s.anomaly_class for s in samples], predictions, classes)
    metrics["cross_entropy"] = ce_sum / len(samples)
    rows = [{"image": str(s.image), "object_id": s.object_id, "true_type": s.anomaly_class, "predicted_type": p}
            for s, p in zip(samples, predictions)]
    return metrics, rows


def write_predictions(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def task_state(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items() if not key.startswith("feature_extractor.")}


def train(config, output, source, max_epochs, patience, smoke=False):
    output.mkdir(parents=True, exist_ok=False)
    split, partitions, old = load_type_partitions(config, source)
    classes = old["classes"]
    protected = [source / name for name in ("model.json", "model.npz", "split.json", "validation_predictions.csv", "test_predictions.csv")]
    protected += [Path(path) for path in old["preserved_anomaly_artifacts_sha256"]]
    before = {str(path): sha256(path) for path in protected}
    write_json(output / "split.json", split)
    config = dict(config, epochs=max_epochs)
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    model = SuperSimpleNetTypes(config, classes).to(device_for(config))
    optimizer, scheduler = model.get_optimizers()
    scaler = torch.amp.GradScaler("cuda", enabled=config["device"] == "cuda")
    counts = Counter(s.anomaly_class for s in partitions["train"])
    class_weights = torch.tensor([len(partitions["train"]) / (len(classes) * counts[c]) for c in classes],
                                 device=device_for(config), dtype=torch.float32)
    loader = DataLoader(TypeDataset(partitions["train"], classes, config["image_size"], (model.fh, model.fw), augment=True),
                        batch_size=config["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(config["seed"]))
    manifest = {"status": "running", "model_kind": MODEL_KIND, "classes": classes, "preprocessing": PREPROCESS,
                "image_size": config["image_size"], "seed": config["seed"], "max_epochs": max_epochs,
                "patience": patience, "batch_size": config["batch_size"], "scope": "exploratory_previously_inspected_type_split",
                "unsupported_types": old["unsupported_types"], "split_sha256": sha256(output / "split.json"),
                "class_counts": old["class_counts"], "source_split": str(source / "split.json"),
                "initialization": "ImageNet backbone; fresh SSN adaptor, segmentation and multiclass detection heads",
                "architecture": "Official SuperSimpleNet modules; binary fc_score replaced by K logits; real-mask supervised adaptation",
                "objective": "Official focal + truncated L1 segmentation; class-balanced multiclass cross entropy",
                "synthetic_anomalies": False, "augmentation": "train-only horizontal/vertical flips, mask aligned",
                "selection": "Best validation macro F1; cross entropy breaks ties; test excluded from selection",
                "limitations": ["Project extension; not an official paper multiclass benchmark",
                                "Previously inspected split; not an independent final test",
                                "QS unsupported; known-type scores do not reject unknown defects",
                                "Architecture change does not guarantee removal of acquisition bias"],
                "history": [], "preserved_anomaly_artifacts_sha256": before}
    write_json(output / "model.json", manifest)
    # Check RGB-only preprocessing preserves annotated defects before any fitting.
    for name, rows in partitions.items():
        dataset = TypeDataset(rows, classes, config["image_size"], (model.fh, model.fw))
        for i in range(len(dataset)):
            _, mask, _ = dataset[i]
            if not mask.any():
                raise ValueError("Positive real mask disappeared in preprocessing")
    best_key, stale = None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        totals, segmentations, classifications, correct, n = [], [], [], 0, 0
        started = time.perf_counter()
        for batch, (images, masks, labels) in enumerate(loader, start=1):
            images, masks, labels = images.to(device_for(config)), masks.to(device_for(config)), labels.to(device_for(config))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device_for(config).type, enabled=config["device"] == "cuda"):
                maps, logits = model(images)
            loss, segmentation, classification = supervised_loss(maps, logits, masks, labels, class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {batch}")
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            totals.append(float(loss.detach().cpu())); segmentations.append(float(segmentation.detach().cpu()))
            classifications.append(float(classification.detach().cpu()))
            correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu()); n += len(labels)
            if batch % 30 == 0:
                print(json.dumps({"epoch": epoch, "batch": batch, "batches": len(loader)}), flush=True)
            if smoke and batch == 2:
                break
        validation_samples = partitions["validation"][:3] if smoke else partitions["validation"]
        validation, _ = predict_rows(model, validation_samples, config, classes)
        row = {"epoch": epoch, "mean_loss": float(np.mean(totals)), "segmentation_loss": float(np.mean(segmentations)),
               "classification_loss": float(np.mean(classifications)), "online_augmented_train_accuracy": correct / n,
               "validation_accuracy": validation["accuracy"], "validation_macro_f1": validation["macro_f1"],
               "validation_cross_entropy": validation["cross_entropy"], "seconds": time.perf_counter() - started}
        manifest["history"].append(row)
        key = (validation["macro_f1"], -validation["cross_entropy"])
        if best_key is None or key > best_key:
            best_key, stale = key, 0
            torch.save(task_state(model), output / "model.pt")
            manifest["best_epoch"] = epoch
        else:
            stale += 1
        scheduler.step()
        write_json(output / "model.json", manifest)
        print(json.dumps(row), flush=True)
        if smoke or stale >= patience:
            break
    if smoke:
        manifest.update(status="smoke_only", model_sha256=sha256(output / "model.pt"))
        write_json(output / "model.json", manifest)
        return
    model.load_state_dict(torch.load(output / "model.pt", map_location=device_for(config), weights_only=True), strict=False)
    manifest["metrics"] = {}
    for name in ("train", "validation", "test"):
        metrics, rows = predict_rows(model, partitions[name], config, classes)
        manifest["metrics"][name] = metrics
        write_predictions(output / f"{name}_predictions.csv", rows)
    if any(sha256(Path(path)) != digest for path, digest in before.items()):
        raise RuntimeError("An old protected artifact changed")
    manifest.update(status="completed", model_sha256=sha256(output / "model.pt"),
                    trained_epochs=len(manifest["history"]), old_artifacts_unchanged=True)
    write_json(output / "model.json", manifest)
    print(json.dumps({"output": str(output), "best_epoch": manifest["best_epoch"], "metrics": manifest["metrics"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "smoke", "predict"])
    parser.add_argument("--config", type=Path, default=PROJECT / "config.json")
    parser.add_argument("--source", type=Path, default=PROJECT / "outputs/defect_type_classifier")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("epochs/patience must be positive")
    config = load_config(args.config)
    if args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image (assumed defective)")
        classifier = SuperSimpleNetTypeClassifier(type_model_path(config), config)
        with Image.open(args.image) as image:
            print(json.dumps(classifier.predict(image, config), indent=2))
    else:
        output = (args.output or PROJECT / "outputs/experiments/supersimplenet_types" /
                  datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
        train(config, output, args.source.resolve(), 1 if args.command == "smoke" else args.epochs,
              args.patience, smoke=args.command == "smoke")


if __name__ == "__main__":
    main()
