"""Export verified defect-type metrics as PNG/SVG figures and CSV tables.

Reads existing predictions only. Never trains a model or changes its artifacts.
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

PROJECT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK = "#246a91", "#c47820", "#263746"
SPLITS = (("validation", "Doğrulama", BLUE, ""), ("test", "Keşif testi", ORANGE, "//"))
NOTE = ("Yalnızca gerçek kusurlu görüntülerde AK / HS / ZW tür ayrımı; QS kapsam dışı.\n"
        "Yerel keşif sonuçlarıdır; bağımsız son test ve normal/kusurlu tespit başarısı değildir.")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reviewed_data(source):
    manifest = json.loads((source / "model.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Type training must be completed before visualization")
    split_path = source / "split.json"
    if sha256(split_path) != manifest["split_sha256"]:
        raise ValueError("Type split differs from the model manifest")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    groups = {key: {row["object_id"] for row in rows} for key, rows in split.items()}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if groups[first] & groups[second]:
            raise ValueError(f"Objects cross {first}/{second}")
    classes = manifest["classes"]
    metrics, predictions = {}, {}
    for name, _, _, _ in SPLITS:
        rows = read_csv(source / f"{name}_predictions.csv")
        expected = {(r["image"], r["object_id"], r["type"]) for r in split[name]}
        observed = {(r["image"], r["object_id"], r["true_type"]) for r in rows}
        if expected != observed or len(rows) != len(expected):
            raise ValueError(f"{name} prediction membership does not match the frozen split")
        truth = [r["true_type"] for r in rows]
        guessed = [r["predicted_type"] for r in rows]
        if not set(truth + guessed).issubset(classes):
            raise ValueError(f"Unexpected classes in {name}")
        report = classification_report(truth, guessed, labels=classes, output_dict=True, zero_division=0)
        result = {"images": len(rows), "correct": sum(a == b for a, b in zip(truth, guessed)),
                  "accuracy": float(accuracy_score(truth, guessed)),
                  "macro_f1": float(f1_score(truth, guessed, labels=classes, average="macro", zero_division=0)),
                  "weighted_f1": float(report["weighted avg"]["f1-score"]),
                  "confusion_matrix": confusion_matrix(truth, guessed, labels=classes).tolist(),
                  "per_class": {label: report[label] for label in classes}}
        stored = manifest["metrics"][name]
        for key in ("accuracy", "macro_f1"):
            if not np.isclose(result[key], stored[key], atol=1e-12, rtol=0):
                raise ValueError(f"{name} {key} differs from manifest")
        if result["images"] != stored["images"] or result["confusion_matrix"] != stored["confusion_matrix"]:
            raise ValueError(f"{name} count/matrix differs from manifest")
        for label in classes:
            for key in ("precision", "recall", "f1-score", "support"):
                if not np.isclose(report[label][key], stored["per_class"][label][key], atol=1e-12, rtol=0):
                    raise ValueError(f"{name}/{label}/{key} differs from manifest")
        metrics[name], predictions[name] = result, rows
    return manifest, metrics, predictions


def percent(value):
    return f"{value * 100:.2f}%".replace(".", ",")


def style_axis(ax):
    ax.set_ylim(0, 1.14)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e0e5", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#93a1ac")
    ax.tick_params(length=0, pad=8)


def draw_confusion(ax, result, classes, title, maximum):
    matrix = np.asarray(result["confusion_matrix"])
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
    ax.set(xticks=range(len(classes)), xticklabels=classes,
           yticks=range(len(classes)), yticklabels=classes,
           xlabel="Tahmin edilen tür", ylabel="Gerçek tür")
    ax.set_title(f"{title} · n={result['images']} · {result['correct']} doğru", pad=15, fontweight="bold")
    for row in range(len(classes)):
        for column in range(len(classes)):
            value = matrix[row, column]
            fraction = value / matrix[row].sum() if matrix[row].sum() else 0
            ax.text(column, row, f"{value}\n{percent(fraction)}", ha="center", va="center",
                    fontsize=12, color="white" if value > maximum * 0.68 else INK)
    ax.set_xticks(np.arange(-0.5, len(classes), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def draw_overall(ax, metrics):
    keys = ("accuracy", "macro_f1", "weighted_f1")
    x, width = np.arange(len(keys)), 0.34
    for index, (name, label, color, hatch) in enumerate(SPLITS):
        values = [metrics[name][key] for key in keys]
        bars = ax.bar(x + (index - 0.5) * width, values, width, label=label,
                      color=color, edgecolor="white", hatch=hatch)
        ax.bar_label(bars, labels=[percent(v) for v in values], padding=5 + index * 17, fontsize=10)
    ax.set_xticks(x, ["Accuracy", "Macro F1", "Ağırlıklı F1"])
    ax.set_title("Genel sınıflandırma metrikleri", pad=14, fontweight="bold")
    style_axis(ax)


def draw_per_class(ax, metrics, classes, key, title):
    x, width = np.arange(len(classes)), 0.34
    for index, (name, label, color, hatch) in enumerate(SPLITS):
        values = [metrics[name]["per_class"][kind][key] for kind in classes]
        bars = ax.bar(x + (index - 0.5) * width, values, width, label=label,
                      color=color, edgecolor="white", hatch=hatch)
        ax.bar_label(bars, labels=[percent(v) for v in values], padding=5 + index * 17, fontsize=10)
    ax.set_xticks(x, classes)
    ax.set_title(title, pad=14, fontweight="bold")
    style_axis(ax)


def export(fig, directory, name, bottom=0.15, top=0.85):
    fig.subplots_adjust(left=0.08, right=0.96, bottom=bottom, top=top, wspace=0.35, hspace=0.46)
    fig.text(0.5, 0.025, NOTE, ha="center", va="bottom", fontsize=10, color="#536471", linespacing=1.5)
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Model directory; defaults to the active type backend in config.json")
    parser.add_argument("--output", type=Path, help="New output directory; never overwrites an existing run")
    parser.add_argument("--refresh", action="store_true", help="Refresh own figures/tables in --output only if source hashes still match")
    args = parser.parse_args()
    config = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    if config.get("defect_type_backend") == "supersimplenet":
        active = Path(config.get("supersimplenet_type_model", "outputs/supersimplenet_types/model.pt"))
    else:
        active = Path(config.get("defect_type_model", "outputs/defect_type_classifier/model.npz"))
    active = active if active.is_absolute() else PROJECT / active
    source = (args.source or active.parent).resolve()
    manifest, metrics, predictions = reviewed_data(source)
    family = "supersimplenet_types" if manifest.get("model_kind") == "supersimplenet_multiclass_v1" else "defect_type_classifier"
    output = (args.output or (PROJECT / "outputs/analysis" / family /
                             datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if args.refresh:
        if args.output is None:
            parser.error("--refresh requires an explicit --output")
        previous = json.loads((output / "metrics_summary.json").read_text(encoding="utf-8"))
        if previous["source_directory"] != str(source) or any(
                sha256(Path(path)) != digest for path, digest in previous["source_sha256"].items()):
            raise ValueError("Refusing to refresh figures from different/changed source artifacts")
    else:
        output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "svg.fonttype": "none"})
    classes = manifest["classes"]
    maximum = max(max(map(max, value["confusion_matrix"])) for value in metrics.values())
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5))
    fig.suptitle("Kusur türü · Karışıklık matrisleri", fontsize=19, fontweight="bold", y=0.98)
    for ax, (name, title, _, _) in zip(axes, SPLITS):
        draw_confusion(ax, metrics[name], classes, title, maximum)
    fig.text(0.5, 0.90, f"Hücreler: görüntü sayısı ve gerçek tür içindeki yüzde · Ortak renk ölçeği: 0–{maximum} görüntü",
             ha="center", fontsize=10)
    export(fig, output, "confusion_matrices", bottom=0.23, top=0.80)

    fig, ax = plt.subplots(figsize=(9, 5.8))
    draw_overall(ax, metrics)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False)
    fig.text(0.5, 0.12, " · ".join(f"{label}: {metrics[name]['correct']}/{metrics[name]['images']} doğru"
                                  for name, label, _, _ in SPLITS), ha="center", fontsize=11)
    export(fig, output, "overall_metrics", bottom=0.24, top=0.77)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, key, title in zip(axes, ("precision", "recall", "f1-score"), ("Precision · Kesinlik", "Recall · Duyarlılık", "F1 skoru")):
        draw_per_class(ax, metrics, classes, key, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.97))
    counts = " | ".join(label + ": " + ", ".join(f"{kind} {int(metrics[name]['per_class'][kind]['support'])}"
                                                for kind in classes) for name, label, _, _ in SPLITS)
    fig.text(0.5, 0.13, "Gerçek örnek sayıları · " + counts, ha="center", fontsize=11)
    export(fig, output, "per_class_metrics", bottom=0.24, top=0.80)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.suptitle("Kusur türü sınıflandırması · Performans özeti", fontsize=20, fontweight="bold", y=0.99)
    for ax, (name, title, _, _) in zip(axes[0], SPLITS):
        draw_confusion(ax, metrics[name], classes, title, maximum)
    draw_overall(axes[1, 0], metrics)
    draw_per_class(axes[1, 1], metrics, classes, "f1-score", "Kusur türüne göre F1")
    axes[1, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    export(fig, output, "performance_overview", bottom=0.18, top=0.91)

    overall, per_class, cells, errors = [], [], [], []
    for name, _, _, _ in SPLITS:
        result = metrics[name]
        overall.append({"split": name, **{key: result[key] for key in
                                        ("images", "correct", "accuracy", "macro_f1", "weighted_f1")}})
        for kind in classes:
            per_class.append({"split": name, "class": kind, **result["per_class"][kind]})
        for row, actual in enumerate(classes):
            for column, guessed in enumerate(classes):
                cells.append({"split": name, "true_type": actual, "predicted_type": guessed,
                              "images": result["confusion_matrix"][row][column]})
        errors.extend({"split": name, **row} for row in predictions[name] if row["true_type"] != row["predicted_type"])
    write_csv(output / "overall_metrics.csv", overall)
    write_csv(output / "per_class_metrics.csv", per_class)
    write_csv(output / "confusion_matrices.csv", cells)
    if errors:
        write_csv(output / "misclassifications.csv", errors)
    files = [source / name for name in ("model.json", "split.json", "validation_predictions.csv", "test_predictions.csv")]
    summary = {"source_directory": str(source), "classes": classes, "scope": manifest["scope"],
               "unsupported_types": manifest["unsupported_types"], "metrics": metrics,
               "source_sha256": {str(path): sha256(path) for path in files},
               "checks": ["Recomputed metrics/matrices from prediction CSVs; matched manifest",
                          "Prediction membership matches split; no object overlaps across partitions"],
               "limitations": manifest["limitations"]}
    (output / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# Kusur türü görselleri\n\n"
        "![Performans özeti](performance_overview.png)\n\n"
        "- `confusion_matrices.png/.svg`: doğrulama ve keşif testi; satırlar gerçek, sütunlar tahmin.\n"
        "- `overall_metrics.png/.svg`: accuracy, macro F1 ve ağırlıklı F1.\n"
        "- `per_class_metrics.png/.svg`: tür başına precision, recall ve F1.\n"
        "- CSV tabloları ve `metrics_summary.json`: grafiklerin kesin değerleri, kaynaklar ve kontroller.\n\n"
        + NOTE.replace("\n", " ") + "\n\n"
        "Grafikler mevcut tahmin CSV'lerinden yeniden hesaplandı; model eğitilmedi ve eski çıktılar değiştirilmedi.\n\n"
        "Yeniden üretim: `.venv_gpu/Scripts/python.exe experiments/visualize_defect_types.py`\n",
        encoding="utf-8")
    print(json.dumps({"output": str(output), "figures": 4, "formats": ["png", "svg"],
                      "metrics_recomputed_and_matched": True}, indent=2))


if __name__ == "__main__":
    main()
