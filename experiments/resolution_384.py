"""Compare 5/10/30 checkpoints on one fixed-schedule local-pilot run.

The existing test is explicitly exploratory because it has already been inspected.
Core prototype/model sources and their outputs are preserved.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("TORCH_HOME", str(PROJECT / "model-cache"))
import prototype as p


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def task_state(model):
    return {key: value for key, value in model.state_dict().items()
            if not key.startswith("feature_extractor")}


def loss_components(model, images):
    # Same objective as prototype.official_training_loss; exposed terms for logging.
    batch = images.shape[0]
    mask = torch.zeros((batch, 1, model.fh, model.fw), device=images.device)
    label = torch.zeros(batch, device=images.device)
    anomaly_map, score, mask, label = model(images, mask, label)
    seg_focal = p.focal_loss(torch.sigmoid(anomaly_map), mask, reduction=None)
    seg_l1 = torch.zeros_like(anomaly_map)
    seg_l1[mask == 0] = torch.clamp(anomaly_map[mask == 0] + 0.5, min=0)
    seg_l1[mask > 0] = torch.clamp(-anomaly_map[mask > 0] + 0.5, min=0)
    good = seg_l1[mask == 0]
    bad = seg_l1[mask > 0]
    segmentation = good.mean() + (bad.mean() if bad.numel() else 0) + seg_focal.mean()
    classification = p.focal_loss(torch.sigmoid(score), label)
    return segmentation + classification, segmentation, classification


def evaluate(model, config, validation, exploratory, directory, epoch, history):
    saved_rng = rng_state()
    try:
        evaluation_config = dict(config, output_dir=str(directory),
                                 checkpoint=str(directory / "weights.pt"))
        scores = p.score_samples(model, validation, evaluation_config,
                                 directory / "validation.csv", metrics=False)
        threshold = float(np.quantile(scores, config["normal_false_positive_quantile"]))
        write_json(directory / "training.json", {
            "threshold": threshold, "quantile": config["normal_false_positive_quantile"],
            "validation_images": len(validation), "epochs": epoch, "history": history,
            "method": "held-out normal validation; fixed absolute LR schedule",
            "evaluation_role": "previously inspected test; exploratory comparison"})
        metrics = p.score_samples(model, exploratory, evaluation_config,
                                  directory / "test_results.csv")
        return dict(epoch=epoch, checkpoint=str(directory / "weights.pt"), **metrics)
    finally:
        # Evaluation may consume random numbers inside torchvision transforms.
        # Restore the training stream so checkpoint evaluation cannot alter later epochs.
        restore_rng(saved_rng)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to((PROJECT / "outputs").resolve()):
        raise ValueError("Experiment output must be inside this project's outputs directory")
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)

    config = p.load_config(PROJECT / "config.json")
    config["image_size"] = 384
    if config["batch_size"] != 2:
        raise ValueError("This comparison requires batch size 2")
    config["epochs"] = 1 if args.smoke else 30
    samples = p.load_samples(config)
    train, validation = p.train_validation_split(samples["train"], config)
    exploratory = samples["test"]
    if args.smoke:
        validation = validation[:2]
        exploratory = ([next(s for s in exploratory if s.label == 0)] +
                       [next(s for s in exploratory if s.label == 1)])

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = p.new_model(config)
    device = p.device_for(config)
    optimizer, _ = model.get_optimizers()
    gamma = model.config["gamma"]
    scheduler = MultiStepLR(optimizer, milestones=[4], gamma=gamma)
    loader = DataLoader(p.ImageDataset(train, config["image_size"]),
                        batch_size=config["batch_size"], shuffle=True, num_workers=0)
    history, comparisons = [], []
    start_epoch = 1

    if args.resume:
        # Only read a checkpoint produced locally by this experiment runner.
        resume = torch.load(output / "resume.pt", map_location="cpu", weights_only=False)
        incompatible = model.load_state_dict(resume["model"], strict=False)
        if incompatible.unexpected_keys or any(not k.startswith("feature_extractor")
                                               for k in incompatible.missing_keys):
            raise ValueError("Resume task parameters do not match the model")
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        history, comparisons = resume["history"], resume["comparisons"]
        start_epoch = resume["epoch"] + 1
        restore_rng(resume["rng"])

    if not args.resume:
        tracked = [PROJECT / "prototype.py", PROJECT / "config.json",
                   Path(config["split_json"]), PROJECT / "outputs/weights.pt",
                   PROJECT / "official-SuperSimpleNet/model/supersimplenet.py",
                   PROJECT / "official-SuperSimpleNet/model/feature_extractor.py",
                   PROJECT / "official-SuperSimpleNet/common/loss.py",
                   PROJECT / "official-SuperSimpleNet/common/perlin_noise.py",
                   Path(__file__).resolve()]
        write_json(output / "experiment.json", {
            "kind": "smoke" if args.smoke else "controlled_resolution_384_comparison",
            "config": config, "lr_milestones": [4], "lr_gamma": gamma,
            "comparison_epochs": [1] if args.smoke else [5, 10, 30],
            "train_images": len(train), "validation_images": len(validation),
            "exploratory_images": len(exploratory),
            "evaluation_role": "previously inspected test; exploratory only",
            "experiment_output_dir": str(output),
            "initialization": "ImageNet backbone and freshly initialized task heads",
            "evaluation_rng_preserved": True,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
            "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in tracked}})

    if args.smoke:
        images = torch.stack([p.ImageDataset(train, config["image_size"])[i][0] for i in range(2)]).to(device)
        model.train()
        saved_rng = rng_state()
        with torch.no_grad():
            original = p.official_training_loss(model, images)
            restore_rng(saved_rng)
            expanded, _, _ = loss_components(model, images)
        torch.testing.assert_close(original, expanded, rtol=0, atol=1e-6)
        print(json.dumps({"event": "criterion_compatibility_passed"}), flush=True)
        del images, original, expanded

    comparison_epochs = {1} if args.smoke else {5, 10, 30}
    for epoch in range(start_epoch, config["epochs"] + 1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        p.sync(device)
        started = time.perf_counter()
        learning_rates = [g["lr"] for g in optimizer.param_groups]
        losses, segmentations, classifications = [], [], []
        for batch_no, (images, _) in enumerate(loader):
            images = images.to(device)
            optimizer.zero_grad()
            loss, segmentation, classification = loss_components(model, images)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {batch_no}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            segmentations.append(float(segmentation.detach().cpu()))
            classifications.append(float(classification.detach().cpu()))
            if (batch_no + 1) % 60 == 0:
                print(json.dumps({"event": "batch_progress", "epoch": epoch,
                                  "batches": batch_no + 1}), flush=True)
            if args.smoke and batch_no == 1:
                break
        scheduler.step()
        p.sync(device)
        row = {"epoch": epoch, "mean_loss": float(np.mean(losses)),
               "segmentation_loss": float(np.mean(segmentations)),
               "classification_loss": float(np.mean(classifications)),
               "batches": len(losses), "learning_rates_used": learning_rates,
               "training_seconds": time.perf_counter() - started,
               "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
               "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
        history.append(row)
        directory = output / "checkpoints" / f"epoch_{epoch:03}"
        model.save_model(directory)
        write_json(output / "history.json", history)
        print(json.dumps({"event": "epoch_complete", **row}), flush=True)
        if epoch in comparison_epochs:
            print(json.dumps({"event": "evaluation_start", "epoch": epoch}), flush=True)
            comparison = evaluate(model, config, validation, exploratory,
                                  directory, epoch, history.copy())
            comparisons.append(comparison)
            write_json(output / "comparison.json", comparisons)
            print(json.dumps({"event": "evaluation_complete", **comparison}), flush=True)
        resume = {"epoch": epoch, "model": task_state(model),
                  "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                  "rng": rng_state(), "history": history, "comparisons": comparisons}
        temporary = output / "resume.tmp"
        torch.save(resume, temporary)
        temporary.replace(output / "resume.pt")
    write_json(output / "complete.json", {"status": "completed", "smoke": args.smoke,
                                          "epochs": config["epochs"], "comparisons": comparisons})
    print(json.dumps({"event": "run_complete", "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()

