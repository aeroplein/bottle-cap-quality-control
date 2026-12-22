"""Read-only model audit: duplicates, train-only scaling, generalization diagnostics.

All new fits are diagnostic, discarded, and never replace the deployed model.
Cross-validation/learning curves use ONLY the original type train + validation.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from skimage.metrics import structural_similarity
from threadpoolctl import threadpool_limits

from defect_types import extract_features, linear_probabilities, new_extractor, sha256
from prototype import load_config, load_samples


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(y, probabilities, classes):
    prediction = np.asarray(classes)[np.argmax(probabilities, axis=1)]
    return {"images": len(y), "accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, labels=classes, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y, probabilities, labels=classes))}


def fit_model(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=2000, random_state=42))
    model.fit(x, y)
    return model


def corner_vector(pixels):
    blocks = [pixels[:51, :51], pixels[:51, -51:], pixels[-51:, :51], pixels[-51:, -51:]]
    vector = []
    for block in blocks:
        vector.extend(block.mean(axis=(0, 1)) / 255)
        vector.extend(block.std(axis=(0, 1)) / 255)
        for channel in range(3):
            vector.extend(np.histogram(block[:, :, channel], bins=16, range=(0, 256), density=True)[0])
    return vector


def image_inventory(samples):
    records, thumbnails, corner_vectors = [], {}, {}
    for index, sample in enumerate(samples):
        path = sample.image.resolve()
        raw_hash = sha256(path)
        with Image.open(path) as handle:
            original = handle.convert("RGB")
            pixel_hash = hashlib.sha256(str(original.size).encode() + original.tobytes()).hexdigest()
            resized = original.resize((256, 256), Image.Resampling.BILINEAR)
            pixels = np.asarray(resized)
            input_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
            gray = np.asarray(original.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
            low = dctn(gray, norm="ortho")[:8, :8].flatten()[1:]
            bits = low > np.median(low)
            phash = sum(int(value) << bit for bit, value in enumerate(bits))
            thumbnails[str(path)] = np.asarray(resized.convert("L").resize((128, 128)), dtype=np.uint8)
            corner_vectors[str(path)] = corner_vector(pixels)
        timestamp = re.search(r"_(\d{14})$", path.stem).group(1)
        records.append({"image": str(path), "object_id": sample.object_id,
                        "type": sample.anomaly_class, "anomaly_split": sample.split,
                        "timestamp": timestamp, "file_sha256": raw_hash,
                        "native_rgb_sha256": pixel_hash, "resized_rgb_sha256": input_hash,
                        "phash63": str(phash)})
        if (index + 1) % 200 == 0:
            print(f"Image inventory {index + 1}/{len(samples)}", flush=True)
    return records, thumbnails, corner_vectors


def duplicates(records, split_by_path, split_key, scope):
    results = {}
    for field in ("file_sha256", "native_rgb_sha256", "resized_rgb_sha256"):
        groups = defaultdict(list)
        for row in records:
            if row["image"] in split_by_path:
                groups[row[field]].append(row)
        matches = []
        for rows in groups.values():
            sides = {split_by_path[row["image"]] for row in rows}
            if len(rows) > 1 and len(sides) > 1:
                matches.append([{split_key: split_by_path[r["image"]], "image": r["image"]} for r in rows])
        results[field] = {"cross_partition_duplicate_groups": len(matches), "matches": matches}
    return {"scope": scope, "checks": results}


def nearest_pairs(records, split_by_path, thumbnails, output):
    selected = [r for r in records if r["image"] in split_by_path]
    candidates = []
    for index, first in enumerate(selected):
        for second in selected[index + 1:]:
            if split_by_path[first["image"]] == split_by_path[second["image"]]:
                continue
            distance = (int(first["phash63"]) ^ int(second["phash63"])).bit_count()
            if distance <= 6:
                candidates.append((distance, first, second))
    candidates.sort(key=lambda item: item[0])
    rows = []
    for distance, first, second in candidates:
        a, b = thumbnails[first["image"]], thumbnails[second["image"]]
        rows.append({"image_a": first["image"], "image_b": second["image"],
                     "split_a": split_by_path[first["image"]], "split_b": split_by_path[second["image"]],
                     "type_a": first["type"], "type_b": second["type"], "phash_hamming": distance,
                     "ssim_gray128": float(structural_similarity(a, b, data_range=255))})
    rows.sort(key=lambda r: (-r["ssim_gray128"], r["phash_hamming"]))
    write_csv(output / "near_duplicate_candidates.csv", rows)
    # High similarity is a screening flag, not proof of the same physical object.
    if rows:
        canvas = Image.new("RGB", (960, min(6, len(rows)) * 295), "white")
        draw = ImageDraw.Draw(canvas)
        for index, row in enumerate(rows[:6]):
            for side, x in (("a", 30), ("b", 510)):
                with Image.open(row[f"image_{side}"]) as handle:
                    original = handle.convert("RGB")
                    original.thumbnail((256, 256))
                    canvas.paste(original, (x, index * 295 + 30))
                draw.text((x, index * 295 + 8),
                          f"{row[f'type_{side}']} / {row[f'split_{side}']} / {Path(row[f'image_{side}']).parent.name}", fill="black")
            draw.text((310, index * 295 + 120), f"pHash={row['phash_hamming']}\nSSIM={row['ssim_gray128']:.4f}", fill="black")
        canvas.save(output / "nearest_cross_split_pairs.png")
    return {"screen": "pHash63 Hamming <=6 then grayscale128 SSIM; candidates are NOT proven duplicates",
            "candidate_pairs": len(rows), "highest_ssim": rows[0] if rows else None,
            "pairs_ssim_at_least_099": sum(r["ssim_gray128"] >= 0.99 for r in rows)}


def diagnostic_fits(x, y, groups, classes, timestamp, corners, original_indices, output):
    development = np.concatenate((original_indices["train"], original_indices["validation"]))
    dx, dy, dg = x[development], y[development], groups[development]
    folds, learning, permuted = [], [], []
    for seed in (42, 123, 2026):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (training, validation) in enumerate(splitter.split(dx, dy, dg), start=1):
            assert not set(dg[training]) & set(dg[validation])
            model = fit_model(dx[training], dy[training])
            entry = {"seed": seed, "fold": fold, "train_images": len(training),
                     "train": score(dy[training], model.predict_proba(dx[training]), classes),
                     "validation": score(dy[validation], model.predict_proba(dx[validation]), classes)}
            folds.append(entry)
            if seed == 42:
                for fraction in (0.25, 0.5, 1.0):
                    subset = training
                    if fraction < 1:
                        chooser = StratifiedShuffleSplit(n_splits=1, train_size=fraction, random_state=42)
                        selected, _ = next(chooser.split(dx[training], dy[training]))
                        subset = training[selected]
                    fitted = model if fraction == 1 else fit_model(dx[subset], dy[subset])
                    learning.append({"fold": fold, "fraction": fraction, "train_images": len(subset),
                                     "train_accuracy": float(fitted.score(dx[subset], dy[subset])),
                                     "validation_accuracy": float(fitted.score(dx[validation], dy[validation]))})
        print(f"Development-only 5-fold seed {seed} complete", flush=True)
    tr, va = original_indices["train"], original_indices["validation"]
    rng = np.random.default_rng(2026)
    for repeat in range(10):
        model = fit_model(x[tr], rng.permutation(y[tr]))
        permuted.append(score(y[va], model.predict_proba(x[va]), classes))
    # A deliberately non-image baseline reveals label/acquisition-time association.
    time_model = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42)
    time_model.fit(timestamp[tr], y[tr])
    corner_model = fit_model(corners[tr], y[tr])
    baselines = {"timestamp_only_NOT_a_model_input": {}, "corner_pixels_only_NOT_guaranteed_pure_background": {}}
    for name in ("train", "validation", "test"):
        ix = original_indices[name]
        baselines["timestamp_only_NOT_a_model_input"][name] = score(y[ix], time_model.predict_proba(timestamp[ix]), classes)
        baselines["corner_pixels_only_NOT_guaranteed_pure_background"][name] = score(y[ix], corner_model.predict_proba(corners[ix]), classes)
    blocked = []
    for reverse in (False, True):
        train, validation = [], []
        for label in classes:
            members = development[y[development] == label]
            members = members[np.argsort(timestamp[members, 0])]
            n = max(1, round(len(members) * 0.2))
            if reverse:
                validation.extend(members[:n]); train.extend(members[n:])
            else:
                validation.extend(members[-n:]); train.extend(members[:-n])
        train, validation = np.asarray(train), np.asarray(validation)
        fitted = fit_model(x[train], y[train])
        blocked.append({"scheme": "earliest20_per_class_held_out" if reverse else "latest20_per_class_held_out",
                        "train": score(y[train], fitted.predict_proba(x[train]), classes),
                        "validation": score(y[validation], fitted.predict_proba(x[validation]), classes),
                        "limitation": "Within each class chronology; NOT independent acquisition sessions"})
    cv = {key: {metric: {"mean": float(np.mean([r[key][metric] for r in folds])),
                        "std": float(np.std([r[key][metric] for r in folds])),
                        "min": float(min(r[key][metric] for r in folds)),
                        "max": float(max(r[key][metric] for r in folds))}
                for metric in ("accuracy", "macro_f1", "log_loss")} for key in ("train", "validation")}
    write_csv(output / "learning_curve.csv", learning)
    return {"scope": "15 folds: 3 seeds x 5, original development 210 only; original test excluded",
            "cv_summary": cv, "folds": folds, "learning_curve": learning,
            "shuffled_training_label_validation": {"repeats": 10,
                "mean_accuracy": float(np.mean([r["accuracy"] for r in permuted])), "runs": permuted},
            "diagnostic_baselines": baselines, "chronology_diagnostics": blocked,
            "cv_warning": "Repeated folds share observations; spread is not a confidence interval or independent test"}


def plots(result, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), layout="constrained")
    names = ["train", "validation", "test"]
    values = [result["saved_model_scores"][key]["accuracy"] for key in names]
    bars = axes[0].bar(["Eğitim", "Doğrulama", "Keşif testi"], np.array(values) * 100,
                       color=["#647684", "#246a91", "#c47820"])
    axes[0].bar_label(bars, labels=[f"%{v*100:.2f}" for v in values], padding=5)
    axes[0].set_title("Kaydedilmiş tür modeli")
    learning = result["robustness"]["learning_curve"]
    for key, label, color, style in (("train_accuracy", "Eğitim", "#647684", "--"),
                                      ("validation_accuracy", "Doğrulama", "#246a91", "-")):
        fractions = sorted({r["fraction"] for r in learning})
        means = [np.mean([r[key] for r in learning if r["fraction"] == f]) * 100 for f in fractions]
        axes[1].plot(np.array(fractions) * 100, means, style, marker="o", label=label, color=color)
    axes[1].set(xlabel="Her foldun eğitim verisinin kullanılan yüzdesi", title="Öğrenme eğrisi · 5 fold ortalaması")
    axes[1].legend(frameon=False)
    folds = result["robustness"]["folds"]
    values = [r["validation"]["accuracy"] * 100 for r in folds]
    axes[2].scatter(range(1, len(values) + 1), values, color="#246a91")
    axes[2].axhline(np.mean(values), color="#647684", ls="--", label=f"Ortalama %{np.mean(values):.2f}")
    axes[2].set(title="Geliştirme verisinde 15 fold", xlabel="Fold sırası")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_ylim(0, 112); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_ylabel("Accuracy (%)")
        ax.grid(axis="y", alpha=0.2); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Kusur türü · Ezberleme ve bölme duyarlılığı kontrolü", fontsize=17, fontweight="bold")
    fig.supxlabel("Yerel keşif tanılaması · QS yok · Yeni çekim oturumu/kamera genellemesini kanıtlamaz", fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"overfit_diagnostics.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume own incomplete audit using cached frozen features")
    args = parser.parse_args()
    config = load_config(PROJECT / "config.json")
    source = PROJECT / "outputs/defect_type_classifier"
    manifest = json.loads((source / "model.json").read_text(encoding="utf-8"))
    split = json.loads((source / "split.json").read_text(encoding="utf-8"))
    protected = [source / name for name in ("model.npz", "model.json", "split.json", "validation_predictions.csv", "test_predictions.csv")]
    protected += [Path(p) for p in manifest["preserved_anomaly_artifacts_sha256"]]
    before = {str(p): sha256(p) for p in protected}
    output = (args.output or PROJECT / "outputs/analysis/defect_type_audit" /
              datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if args.resume:
        if args.output is None:
            parser.error("--resume requires --output")
        result = json.loads((output / "audit.json").read_text(encoding="utf-8"))
        if result["status"] != "running":
            raise ValueError("Only an incomplete audit can be resumed")
    else:
        output.mkdir(parents=True, exist_ok=False)
    samples = load_samples(config)
    all_samples = samples["train"] + samples["test"]
    lookup = {str(s.image.resolve()): s for s in all_samples}
    type_rows = [dict(row, type_split=name) for name, rows in split.items() for row in rows]
    type_paths = {str(Path(row["image"]).resolve()): row["type_split"] for row in type_rows}
    original_paths = {str(s.image.resolve()): s.split for s in all_samples}
    if args.resume:
        corners = {}
        for row in type_rows:
            path = Path(row["image"]).resolve()
            with Image.open(path) as handle:
                corners[str(path)] = corner_vector(np.asarray(handle.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)))
    else:
        inventory, thumbnails, corners = image_inventory(all_samples)
        write_csv(output / "image_inventory.csv", inventory)
        result = {"status": "running", "scope": "current defect-type classifier plus original anomaly split duplicate screening",
              "type_exact_duplicates": duplicates(inventory, type_paths, "type_split", "263 type images"),
              "anomaly_exact_duplicates": duplicates(inventory, original_paths, "anomaly_split", "756 original C1 images"),
              "type_path_overlap": len(type_rows) - len(type_paths),
              "type_object_overlap": {}, "anomaly_object_overlap": len({s.object_id for s in samples["train"]} & {s.object_id for s in samples["test"]}),
              "original_type_data_source": dict(Counter(row["source_split"] for row in type_rows)),
                  "near_duplicates": nearest_pairs(inventory, type_paths, thumbnails, output)}
    groups = {key: {row["object_id"] for row in rows} for key, rows in split.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        result["type_object_overlap"][f"{a}/{b}"] = len(groups[a] & groups[b])
    save_json(output / "audit.json", result)
    print("Duplicate screening complete; extracting frozen image features", flush=True)
    ordered = [lookup[str(Path(row["image"]).resolve())] for row in type_rows]
    if args.resume and (output / "frozen_features.npy").is_file():
        x = np.load(output / "frozen_features.npy", allow_pickle=False)
        assert x.shape == (len(ordered), manifest["feature_dimension"])
    else:
        extractor = new_extractor(config)
        x = np.concatenate([extract_features(extractor, [lookup[str(Path(row['image']).resolve())] for row in rows], config)
                            for rows in split.values()])
        np.save(output / "frozen_features.npy", x)
    y = np.array([row["type"] for row in type_rows])
    group_ids = np.array([row["object_id"] for row in type_rows])
    ix = {name: np.array([i for i, row in enumerate(type_rows) if row["type_split"] == name]) for name in split}
    classes = manifest["classes"]
    with np.load(source / "model.npz", allow_pickle=False) as artifact:
        train_scaler = StandardScaler().fit(x[ix["train"]])
        result["scaler_checks"] = {"absolute_tolerance": 2e-5,
                                   "tolerance_note": "GPU/batch-shape floating point reproducibility; numeric compatibility, not bitwise equality",
                                   "train_mean_matches_saved": bool(np.allclose(train_scaler.mean_, artifact["mean"], atol=2e-5, rtol=0)),
                                   "train_scale_matches_saved": bool(np.allclose(train_scaler.scale_, artifact["scale"], atol=2e-5, rtol=0)),
                                   "max_train_mean_abs_difference": float(np.max(np.abs(train_scaler.mean_ - artifact["mean"]))),
                                   "max_train_scale_abs_difference": float(np.max(np.abs(train_scaler.scale_ - artifact["scale"]))),
                                   "max_all_data_mean_abs_difference": float(np.max(np.abs(x.astype(float).mean(axis=0) - artifact["mean"]))),
                                   "all_data_mean_matches_saved": bool(np.allclose(x.astype(float).mean(axis=0), artifact["mean"], atol=2e-5, rtol=0))}
        probabilities = linear_probabilities(x, artifact["mean"], artifact["scale"], artifact["coef"], artifact["intercept"])
    result["saved_model_scores"] = {name: score(y[indices], probabilities[indices], classes) for name, indices in ix.items()}
    assert result["scaler_checks"]["train_mean_matches_saved"] and result["scaler_checks"]["train_scale_matches_saved"]
    predictions = []
    for index, row in enumerate(type_rows):
        predictions.append({**row, "predicted_type": classes[int(probabilities[index].argmax())]})
    write_csv(output / "all_saved_model_predictions.csv", predictions)
    for name in ("validation", "test"):
        with (source / f"{name}_predictions.csv").open(encoding="utf-8", newline="") as handle:
            expected = {row["image"]: row["predicted_type"] for row in csv.DictReader(handle)}
        assert all(expected[row["image"]] == row["predicted_type"] for row in predictions if row["type_split"] == name)
    times = np.array([(datetime.strptime(Path(row["image"]).stem.rsplit("_", 1)[-1], "%Y%m%d%H%M%S") -
                       datetime(2023, 1, 1)).total_seconds() for row in type_rows]).reshape(-1, 1)
    corner_x = np.array([corners[str(Path(row["image"]).resolve())] for row in type_rows])
    result["capture_time_ranges"] = {label: {"first": min(Path(r["image"]).stem.rsplit("_", 1)[-1] for r in type_rows if r["type"] == label),
                                           "last": max(Path(r["image"]).stem.rsplit("_", 1)[-1] for r in type_rows if r["type"] == label)} for label in classes}
    print("Checking development-only CV, learning curves, shuffled labels and shortcuts", flush=True)
    with threadpool_limits(limits=1):
        result["robustness"] = diagnostic_fits(x, y, group_ids, classes, times, corner_x, ix, output)
    after = {str(p): sha256(p) for p in protected}
    assert before == after, "An existing protected artifact changed"
    result.update(status="completed", existing_artifacts_unchanged=True, source_sha256=before,
                  limitations=["Folder IDs are declared sample identities; independent physical identity records are absent",
                               "Perceptual similarity is a candidate screen, not proof of the same cap",
                               "Original test already inspected and reused; CV is development-only",
                               "Timestamp/corners are diagnostic probes; strong results do not prove the full model uses those cues",
                               "No independent acquisition-session or real-camera evaluation available"])
    save_json(output / "audit.json", result)
    plots(result, output)
    print(json.dumps({"output": str(output), "scaler": result["scaler_checks"],
                      "saved_model_scores": result["saved_model_scores"],
                      "cv": result["robustness"]["cv_summary"],
                      "baselines": result["robustness"]["diagnostic_baselines"],
                      "chronology": result["robustness"]["chronology_diagnostics"],
                      "shuffled_label_mean_accuracy": result["robustness"]["shuffled_training_label_validation"]["mean_accuracy"],
                      "near_duplicates": result["near_duplicates"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
