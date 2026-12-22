"""Verify the completed SSN type artifact and its input standardization.

Predictions use the saved model; no fitting or model selection occurs here.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
from PIL import Image

from defect_types import sha256
from prototype import load_config
from supersimplenet_types import SuperSimpleNetTypeClassifier, prepare_cap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(PROJECT / "config.json")
    classifier = SuperSimpleNetTypeClassifier(source / "model.pt", config)
    split = json.loads((source / "split.json").read_text(encoding="utf-8"))
    records, correct, unchanged = [], {key: 0 for key in ("original", "corners_black", "outside_cap_black")}, 0
    for row in split["test"]:
        with Image.open(row["image"]) as handle:
            pixels = np.asarray(handle.convert("RGB")).copy()
        h, w = pixels.shape[:2]
        ys, xs = int(h * 51 / 256), int(w * 51 / 256)
        corners = pixels.copy()
        corners[:ys, :xs] = corners[:ys, -xs:] = corners[-ys:, :xs] = corners[-ys:, -xs:] = 0
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        contours, _ = cv2.findContours((gray > 20).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        keep = np.zeros((h, w), np.uint8)
        cv2.drawContours(keep, [max(contours, key=cv2.contourArea)], -1, 1, -1)
        radius = max(1, round(max(w, h) * 3 / 256))
        keep = cv2.dilate(keep, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0
        outside = pixels.copy(); outside[~keep] = 0
        prepared = []
        guesses = {}
        for name, variant in (("original", pixels), ("corners_black", corners), ("outside_cap_black", outside)):
            image = Image.fromarray(variant)
            prepared.append(np.asarray(prepare_cap(image)[0]))
            result = classifier.predict(image, config)
            guesses[name] = result["predicted_type"]
            correct[name] += result["predicted_type"] == row["type"]
        identical = all(np.array_equal(prepared[0], candidate) for candidate in prepared[1:])
        unchanged += identical
        records.append({"image": row["image"], "true_type": row["type"], **guesses,
                        "prepared_inputs_identical": identical})
    n = len(records)
    summary = {"images": n, "accuracy": {key: value / n for key, value in correct.items()},
               "intervention_space": "Native image resolution; foreground/margin rule matches the new standardizer; not identical to the prior RGB256 audit",
               "identical_standardized_inputs": unchanged,
               "changes_from_original": {key: sum(row[key] != row["original"] for row in records)
                                         for key in ("corners_black", "outside_cap_black")},
               "interpretation": "Only these background interventions tested; session/lighting/generalization not established",
               "old_artifacts_unchanged": all(sha256(Path(path)) == digest for path, digest in
                                              classifier.manifest["preserved_anomaly_artifacts_sha256"].items())}
    assert summary["old_artifacts_unchanged"]
    (output / "background_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "background_verification.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
