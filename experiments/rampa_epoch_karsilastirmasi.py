"""Compare four continuation checkpoints on the local ramp pilot."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rampa_checkpoint_devam import ROOT, digest, metrics, score_images
from prototype import ImageDataset, Sample, device_for, load_config, new_model, official_training_loss

EPOCHS = (1, 3, 5, 10)
PILOT = ROOT / "outputs" / "experiments" / "rampa_devam_20261211"
DATA = ROOT / "outputs" / "kapak_veri"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--crops", type=Path, help="Directory of cropped copies with matching relative filenames")
    args = parser.parse_args()
    output = args.output.resolve()
    image_root = args.crops.resolve() if args.crops else DATA
    config = load_config(ROOT / "config.json")
    source = ROOT / config["app_checkpoint"]
    source_manifest = source.with_name("training.json")
    source_hashes = {path: digest(path) for path in (source, source_manifest)}
    config.update(checkpoint=str(source), epochs=max(EPOCHS))
    quantile = config["normal_false_positive_quantile"]

    with (PILOT / "split.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        name = row["image_path"]
        if digest(DATA / name) != row["sha256"]:
            raise RuntimeError(f"Image changed since the initial pilot: {name}")
        row["input_sha256"] = digest(image_root / name) if args.crops else row["sha256"]
    defective = [row for row in rows if row["label"] == "1"]
    for row in defective[:len(defective) // 2]:
        row["split"] = "validation"
    for row in rows:
        if row["split"] == "calibration":
            row["split"] = "validation"
        elif row["split"] == "test":
            row["split"] = "holdout"
    groups = {
        name: [row for row in rows if row["split"] == name]
        for name in ("train", "validation", "holdout")
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "split.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("split", "label", "image_path", "sha256", "input_sha256"))
        writer.writeheader()
        writer.writerows(rows)

    validation = groups["validation"]
    val_labels = np.array([int(row["label"]) for row in validation])
    holdout = groups["holdout"]
    holdout_labels = np.array([int(row["label"]) for row in holdout])
    samples = [Sample(image_root / row["image_path"], None, 0, "OK", row["image_path"], "ramp", "train")
               for row in groups["train"]]
    torch.hub.set_dir(str(ROOT / "model-cache" / "hub"))
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    model = new_model(config, checkpoint=True)
    optimizer, _ = model.get_optimizers()
    for group in optimizer.param_groups:
        group["lr"] *= 0.1
    device = device_for(config)
    loader = DataLoader(ImageDataset(samples, config["image_size"]), batch_size=config["batch_size"], shuffle=True)
    print(f"{len(samples)} training, {len(validation)} validation, {len(holdout)} holdout images.", flush=True)

    history = []
    checkpoints = []
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "checkpoint", "image_path", "label", "score"))
        for epoch in range(1, max(EPOCHS) + 1):
            model.train()
            losses = []
            for images, _ in loader:
                optimizer.zero_grad()
                loss = official_training_loss(model, images.to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss.")
                loss.backward()
                optimizer.step()
                losses.append(loss.detach().item())
            history.append({"epoch": epoch, "mean_loss": float(np.mean(losses))})
            print(f"Epoch {epoch}: loss {history[-1]['mean_loss']:.6f}", flush=True)
            if epoch not in EPOCHS:
                continue
            checkpoint = output / f"epoch_{epoch:02d}"
            model.save_model(checkpoint)
            scores = score_images(model, [image_root / row["image_path"] for row in validation], config)
            threshold = float(np.quantile(scores[val_labels == 0], quantile))
            result = {"epoch": epoch, **metrics(val_labels, scores, threshold)}
            checkpoints.append(result)
            (checkpoint / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            writer.writerows(("validation", epoch, row["image_path"], row["label"], score)
                             for row, score in zip(validation, scores))
            file.flush()
            print(f"Validation epoch {epoch}: AUC {result['roc_auc']:.4f}, "
                  f"TP {result['tp']}, FN {result['fn']}, FP {result['fp']}", flush=True)

        selected = max(checkpoints, key=lambda row: (row["roc_auc"], -row["epoch"]))
        model.load_model(output / f"epoch_{selected['epoch']:02d}" / "weights.pt")
        holdout_paths = [image_root / row["image_path"] for row in holdout]
        selected_scores = score_images(model, holdout_paths, config)
        writer.writerows(("holdout", selected["epoch"], row["image_path"], row["label"], score)
                         for row, score in zip(holdout, selected_scores))
        model.load_model(source)
        source_scores = score_images(model, holdout_paths, config)
        writer.writerows(("holdout", "source", row["image_path"], row["label"], score)
                         for row, score in zip(holdout, source_scores))

    if any(digest(path) != expected for path, expected in source_hashes.items()):
        raise RuntimeError("The live checkpoint or its threshold changed.")
    original_threshold = float(json.loads(source_manifest.read_text(encoding="utf-8"))["threshold"])
    results = {
        "source_checkpoint": source.relative_to(ROOT).as_posix(),
        "source_sha256": {path.name: value for path, value in source_hashes.items()},
        "image_input": "cropped" if args.crops else "full_frame",
        "counts": {name: {label: sum(row["label"] == label for row in group) for label in ("0", "1")}
                   for name, group in groups.items()},
        "history": history, "validation": checkpoints, "selected_epoch": selected["epoch"],
        "selection": "Highest validation ROC AUC, with ties resolved by the earlier epoch.",
        "holdout_selected": metrics(holdout_labels, selected_scores, selected["threshold"]),
        "holdout_source": metrics(holdout_labels, source_scores, original_threshold),
        "limitation": "Holdout reused images from the initial pilot; physical cap IDs are unavailable.",
    }
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
