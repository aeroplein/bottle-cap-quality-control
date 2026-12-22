"""Compare saved type predictions on identical validation and test images."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "outputs/defect_type_classifier"
NEW = ROOT / "outputs/experiments/supersimplenet_types/20261103_014049_368823"
OUT = ROOT / "outputs/analysis/supersimplenet_types/20261103_014049_368823"
CLASSES = ["AK", "HS", "ZW"]


def read_predictions(directory, split):
    with (directory / f"{split}_predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {row["image"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate prediction images in {directory}/{split}")
    return result


def main():
    scores, matrices, changes = [], [], []
    for split, label in (("validation", "Doğrulama"), ("test", "Keşif testi")):
        old, new = (read_predictions(directory, split) for directory in (OLD, NEW))
        if old.keys() != new.keys():
            raise ValueError(f"Image sets differ in {split}")
        for path, before in old.items():
            after = new[path]
            if (before["true_type"], before["object_id"]) != (after["true_type"], after["object_id"]):
                raise ValueError(f"Ground truth differs for {path}")
            if before["predicted_type"] != after["predicted_type"]:
                changes.append(dict(split=split, **before, ssn_type=after["predicted_type"]))
        truth = [row["true_type"] for row in old.values()]
        for name, rows in (("Doğrusal", old), ("SuperSimpleNet", new)):
            predicted = [rows[path]["predicted_type"] for path in old]
            matrix = confusion_matrix(truth, predicted, labels=CLASSES)
            scores.append((label, name, len(truth), int(matrix.trace()),
                           f1_score(truth, predicted, labels=CLASSES, average="macro")))
            if split == "test":
                matrices.append(matrix)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle("Kusur türü modelleri · Aynı görüntüler üzerinde", fontsize=18, weight="bold")
    for ax, metric in zip(axes[0], ("Doğruluk", "Macro F1")):
        for index, (name, color) in enumerate((("Doğrusal", "#247194"), ("SuperSimpleNet", "#bb681c"))):
            rows = scores[index::2]
            values = [correct / n if metric == "Doğruluk" else f1 for _, _, n, correct, f1 in rows]
            bars = ax.bar(np.arange(2) + (index - 0.5) * 0.32, values, 0.32, color=color, label=name)
            labels = ([f"{correct}/{n}" for _, _, n, correct, _ in rows] if metric == "Doğruluk"
                      else [f"{v:.4f}".replace(".", ",") for v in values])
            ax.bar_label(bars, labels, padding=4)
        ax.set(title=metric, ylim=(0, 1.13), xticks=[0, 1], xticklabels=["Doğrulama", "Keşif testi"])
        if metric == "Doğruluk":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="lower center", facecolor="white", framealpha=1, edgecolor="#dddddd")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    for ax, matrix, name in zip(axes[1], matrices, ("Doğrusal", "SuperSimpleNet")):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(m.max() for m in matrices))
        ax.set(title=f"Keşif testi · {name}", xlabel="Tahmin", ylabel="Gerçek tür",
               xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES)
        for (row, col), count in np.ndenumerate(matrix):
            ax.text(col, row, str(count), ha="center", va="center", fontsize=13,
                    color="white" if count >= 18 else "#142d40")
    fig.supxlabel("AK / HS / ZW · Her bölümde 53 görüntü · Yerel keşif karşılaştırması", fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"model_comparison.{suffix}", dpi=180)
    with (OUT / "model_prediction_changes.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "image", "object_id", "true_type", "predicted_type", "ssn_type"])
        writer.writeheader()
        writer.writerows(changes)
    print(scores)
    print([(row["split"], row["true_type"], row["predicted_type"], row["ssn_type"]) for row in changes])


if __name__ == "__main__":
    main()
