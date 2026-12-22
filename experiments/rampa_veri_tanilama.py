"""Audit paired ramp predictions and test a supervised baseline against a background control."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "kapak_veri"
RUNS = ROOT / "outputs" / "experiments"
FULL = RUNS / "rampa_epoch_karsilastirmasi_20261211"
CROP = RUNS / "rampa_kirpim_egitim_20261211"
CROPS = RUNS / "rampa_kirpim_20261211"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def selected_decisions(directory):
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    selected = str(result["selected_epoch"])
    threshold = result["holdout_selected"]["threshold"]
    rows = [row for row in read_rows(directory / "scores.csv")
            if row["split"] == "holdout" and row["checkpoint"] == selected]
    decisions = {row["image_path"]: (int(row["label"]), float(row["score"]) >= threshold)
                 for row in rows}
    if len(decisions) != len(rows):
        raise ValueError("Duplicate holdout image name.")
    return decisions


def features(path, background_width=None):
    with Image.open(path) as photo:
        if background_width is not None:
            strip = photo.convert("RGB").crop((0, 0, background_width, photo.height))
            return np.asarray(strip.resize((4, 16), Image.Resampling.BOX), dtype=np.float32).ravel()
        gray = photo.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
        return hog(np.asarray(gray), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def evaluate_baseline(train, holdout, directory, background_width=None):
    x_train = np.stack([features(directory / row["image_path"], background_width) for row in train])
    y_train = np.array([int(row["label"]) for row in train])
    x_holdout = np.stack([features(directory / row["image_path"], background_width) for row in holdout])
    y_holdout = np.array([int(row["label"]) for row in holdout])
    classifier = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    classifier.fit(x_train, y_train)
    scores = classifier.decision_function(x_holdout)
    tn, fp, fn, tp = confusion_matrix(y_holdout, scores >= 0, labels=[0, 1]).ravel()
    return {"roc_auc": float(roc_auc_score(y_holdout, scores)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def batch(path):
    # This flag is inferred from filenames, not a documented capture-session ID.
    return "numbered_initial_batch" if Path(path).stem.isdecimal() else "timestamped_later_batch"


def main():
    rows = read_rows(CROP / "split.csv")
    images = {path.relative_to(DATA).as_posix(): path for path in DATA.glob("*/*.jpg")}
    if set(images) != {row["image_path"] for row in rows}:
        raise ValueError("The local dataset differs from the experiment split.")
    for row in rows:
        name = row["image_path"]
        for path, checksum in ((images[name], row["sha256"]), (CROPS / name, row["input_sha256"])):
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Image differs from the split manifest: {path}")

    full, crop = selected_decisions(FULL), selected_decisions(CROP)
    if full.keys() != crop.keys() or any(full[key][0] != crop[key][0] for key in full):
        raise ValueError("The evaluation cohorts differ.")
    paired = {}
    for label in (0, 1):
        transitions = Counter(
            (before, crop[name][1]) for name, (expected, before) in full.items() if expected == label
        )
        paired[str(label)] = {f"{int(before)}_to_{int(after)}": transitions[before, after]
                              for before in (False, True) for after in (False, True)}
    train = [row for row in rows if row["split"] == "train"
             or (row["split"] == "validation" and row["label"] == "1")]
    holdout = [row for row in rows if row["split"] == "holdout"]
    background_width = min(96, min(int(row["left"]) for row in read_rows(CROPS / "kirpma_kaydi.csv")))
    if background_width < 24:
        raise ValueError("The left background strip is too narrow.")
    source_groups = {}
    for name, subset in (("dataset", rows), ("holdout", holdout)):
        counts = Counter((batch(row["image_path"]), row["label"]) for row in subset)
        source_groups[name] = {f"{key[0]}_label_{key[1]}": value for key, value in sorted(counts.items())}
    report = {
        "exact_duplicate_count": len(rows) - len({row["sha256"] for row in rows}),
        "filename_batch_by_label": source_groups,
        "paired_predicted_label_transitions": paired,
        "supervised_diagnostic_counts": {
            name: dict(Counter(row["label"] for row in subset))
            for name, subset in (("train", train), ("holdout", holdout))
        },
        "supervised_crop_hog_logistic": evaluate_baseline(train, holdout, CROPS),
        "background_only_logistic": evaluate_baseline(train, holdout, DATA, background_width),
        "background_strip_width_px": background_width,
        "filename_batch_holdout_roc_auc": float(roc_auc_score(
            [int(row["label"]) for row in holdout],
            [batch(row["image_path"]) == "timestamped_later_batch" for row in holdout],
        )),
        "limitations": [
            "Filename style is a proxy for collection batch, not a verified session ID.",
            "Physical cap IDs are missing and this holdout was previously inspected.",
            "Supervised and anomaly experiments do not have the same training labels.",
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
