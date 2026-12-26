"""Render saved evaluation results without loading the inference models."""

import csv
import json
from io import BytesIO, StringIO

import streamlit as st

from inspection import PROJECT, DEFECT_LABELS

BINARY_SCORES = (
    ("F1", "f1"), ("Precision", "precision"), ("Recall", "recall"),
    ("Image AUROC", "image_auroc"), ("Image AP", "image_average_precision"),
)
CSV_FIELDS = (
    "task", "model_file", "source_report", "split", "level",
    "metric", "class", "actual_class", "predicted_class", "value",
)
SPLIT = "Real-IAD bottle_cap C1 · exploratory test"


def read_report(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def project_path(path):
    try:
        return path.relative_to(PROJECT).as_posix()
    except ValueError:
        return path.name


def score_cards(metrics):
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, f"{value:.4f}")


@st.cache_data(show_spinner=False)
def confusion_plot(labels, matrix):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    # Color encodes the fraction of each actual class assigned to a prediction.
    percentages = [[count / sum(row) if sum(row) else 0 for count in row] for row in matrix]
    colors = LinearSegmentedColormap.from_list("qc_blue", ["#262b35", "#b5cef4"])
    figure = Figure(figsize=(4.8, 2.6 if len(labels) == 2 else 3.1), layout="constrained",
                    facecolor="#1c1d20")
    axes = figure.subplots()
    axes.imshow(percentages, cmap=colors, vmin=0, vmax=1, interpolation="nearest")
    ticks = [label.replace(" ", "\n") for label in labels]
    axes.set_xticks(range(len(labels)), labels=ticks)
    axes.set_yticks(range(len(labels)), labels=ticks)
    axes.set_xlabel("Predicted class", color="#f4f1ea")
    axes.set_ylabel("Actual class", color="#f4f1ea")
    axes.tick_params(length=0, labelcolor="#f4f1ea")
    for spine in axes.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            fraction = percentages[i][j]
            axes.text(j, i, f"{count}\n{100 * fraction:.1f}%", ha="center", va="center",
                      color="#141416" if fraction >= 0.6 else "#f4f1ea", fontsize=10)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=150)
    return buffer.getvalue()


def show_confusion(labels, matrix):
    st.markdown("**Confusion matrix**")
    st.image(confusion_plot(labels, matrix), width=480,
             caption="Cells show image counts and percentages within each actual class.")
    with st.expander("Matrix values"):
        st.table([
            {"Actual ↓ / Predicted →": actual, **dict(zip(labels, counts))}
            for actual, counts in zip(labels, matrix)
        ])


def evaluation_rows(task, model, report_path, values, labels, matrix, pixel_values=(), per_class=()):
    context = {
        "task": task, "model_file": project_path(model),
        "source_report": project_path(report_path), "split": SPLIT,
    }
    rows = [{**context, "level": "image", "metric": key, "value": value}
            for key, value in values]
    rows.extend({**context, "level": "pixel", "metric": key, "value": value}
                for key, value in pixel_values)
    rows.extend({**context, "level": "class", "metric": key, "class": label, "value": value}
                for label, key, value in per_class)
    rows.extend({**context, "level": "image", "metric": "confusion_matrix",
                 "actual_class": actual, "predicted_class": prediction, "value": count}
                for actual, counts in zip(labels, matrix)
                for prediction, count in zip(labels, counts))
    return rows


def export_evaluation(rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def show_binary_evaluation(checkpoint):
    st.subheader("Binary defect detection")
    report_path = checkpoint.with_name("metrics.json")
    try:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        report = read_report(report_path)
        training = read_report(checkpoint.with_name("training.json"))
        if report["threshold"] != training["threshold"]:
            st.info("The saved evaluation threshold differs from the current threshold.")
            return []
        scores = [(label, report[key]) for label, key in BINARY_SCORES]
        tn, fp, fn, tp = report["confusion_matrix_tn_fp_fn_tp"]
        description = (f"{training['epochs']} epochs · {report['images']} images "
                       f"({report['normal']} intact, {report['anomalous']} defective) "
                       f"· Decision threshold {training['threshold']:.5f}")
    except (OSError, KeyError, ValueError, TypeError):
        st.info("No readable evaluation record for this binary model.")
        return []
    st.caption(description)
    score_cards(scores)
    st.markdown(f"**{fn} missed defects** · **{fp} false rejections**")
    labels, matrix = ["Intact", "Defective"], [[tn, fp], [fn, tp]]
    show_confusion(labels, matrix)
    st.caption("Precision is the proportion of rejected caps that were defective. "
               "Recall is the proportion of defects detected. F1 is their harmonic mean.")
    pixel_auroc = report.get("pixel_auroc_resized_256")
    pixel_ap = report.get("pixel_average_precision_resized_256")
    pixel_values = []
    if pixel_auroc is not None and pixel_ap is not None:
        pixel_values = [("pixel_auroc_resized_256", pixel_auroc),
                        ("pixel_average_precision_resized_256", pixel_ap)]
        with st.expander("Heatmap evaluation"):
            st.caption("Pixel metrics use a 256 × 256 grid.")
            score_cards([("Pixel AUROC", pixel_auroc), ("Pixel AP", pixel_ap)])
    st.caption(f"Source · {project_path(report_path)}")
    keys = [key for _, key in BINARY_SCORES] + ["images", "normal", "anomalous", "threshold"]
    return evaluation_rows("binary_detection", checkpoint, report_path,
                           [(key, report[key]) for key in keys], labels, matrix, pixel_values)


def show_type_evaluation(config):
    st.subheader("Defect classification")
    backend = config.get("defect_type_backend", "linear")
    files = {
        "supersimplenet": ("supersimplenet_type_model", "outputs/supersimplenet_types/model.pt"),
        "linear": ("defect_type_model", "outputs/defect_type_classifier/model.npz"),
    }
    try:
        key, default = files[backend]
        model = PROJECT / config.get(key, default)
        if not model.is_file():
            raise FileNotFoundError(model)
        report_path = model.with_suffix(".json")
        manifest = read_report(report_path)
        if manifest["status"] != "completed":
            raise ValueError("Incomplete evaluation")
        report = manifest["metrics"]["test"]
        labels = report["classes"]
        names = [DEFECT_LABELS.get(label, label) for label in labels]
        per_class = [{
            "Defect type": DEFECT_LABELS.get(label, label), "Image": int(report["per_class"][label]["support"]),
            "Precision": f"{report['per_class'][label]['precision']:.4f}",
            "Recall": f"{report['per_class'][label]['recall']:.4f}",
            "F1": f"{report['per_class'][label]['f1-score']:.4f}",
        } for label in labels]
        scores = [("Macro F1", report["macro_f1"]), ("Accuracy", report["accuracy"])]
    except (OSError, KeyError, ValueError, TypeError):
        st.info("No readable test record for this defect classifier.")
        return []
    st.caption(f"{report['images']} labeled defective images · {', '.join(names)}")
    score_cards(scores)
    st.table(per_class)
    show_confusion(names, report["confusion_matrix"])
    st.caption("Macro F1 gives each class equal weight. "
               "This test evaluates the classifier separately on labeled defective images.")
    if config.get("defect_type_min_scores", {}).get(backend) is not None:
        st.caption("This evaluation predates the low-confidence unknown class rule.")
    st.caption(f"Source · {project_path(report_path)}")
    class_values = [(name, key, report["per_class"][label][key])
                    for label, name in zip(labels, names) for key in ("precision", "recall", "f1-score", "support")]
    return evaluation_rows("defect_classification", model, report_path,
                           [(key, report[key]) for key in ("macro_f1", "accuracy", "images")],
                           names, report["confusion_matrix"], per_class=class_values)


def show_evaluation(service):
    st.subheader("Model performance")
    st.caption("Exploratory tests on previously reviewed Real-IAD bottle_cap C1 images. "
               "Independent validation with the production camera is still needed.")
    download = st.empty()
    rows = show_binary_evaluation(service.checkpoint)
    st.divider()
    rows.extend(show_type_evaluation(service.config))
    if rows:
        download.download_button("Download evaluation CSV", export_evaluation(rows),
                                 file_name="model_performance.csv", mime="text/csv",
                                 on_click="ignore")
