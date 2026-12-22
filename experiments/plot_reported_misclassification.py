"""Plot the exact AK image prediction against each checkpoint's own threshold."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/experiments/epochs_5_10_30_fixed_lr_20261025/checkpoints"
ASSETS = ROOT / "ders-notu-ekleri"
filename = "bottle_cap_0121_NG_AK_C1_20230926111650.jpg"
data = []
for epoch in (5, 10, 30):
    directory = RUN / f"epoch_{epoch:03}"
    rows = list(__import__("csv").DictReader(
        (directory / "test_results.csv").open(encoding="utf-8")))
    row = next(r for r in rows if r["image_path"].endswith(filename))
    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    data.append({"epoch": epoch, "score": float(row["score"]),
                 "threshold": float(training["threshold"]),
                 "prediction": row["predicted_label"],
                 "actual_label": row["anomaly_class"]})

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
x = np.arange(len(data))
scores = [d["score"] for d in data]
thresholds = [d["threshold"] for d in data]
colors = ["#bf5962" if d["score"] < d["threshold"] else "#267caa" for d in data]
ax.bar(x, scores, width=.48, color=colors, alpha=.88,
       label="Bu fotoğrafın anomali skoru")
ax.scatter(x, thresholds, marker="D", s=68, color="#303942", zorder=4,
           label="Aynı checkpoint'in karar eşiği")
for i, (score, threshold) in enumerate(zip(scores, thresholds)):
    ax.text(i, 1.16, f"Skor {score:.5f}\nEşik {threshold:.5f}",
            ha="center", va="top", fontsize=10)
    ax.text(i, .12, "kusurlu" if score >= threshold else "normal",
            ha="center", va="bottom", color="white" if score >= threshold else "#303942",
            fontweight="bold")
ax.set(xticks=x, xticklabels=[f'{d["epoch"]} epoch' for d in data],
       ylabel="Anomali skoru / eşik (birimsiz, 0–1)", ylim=(0, 1.29),
       title="Aynı maskeli AK kusuruna üç checkpoint'in verdiği karar")
ax.grid(axis="y", alpha=.18); ax.legend(frameon=False, loc="lower center",
                                         bbox_to_anchor=(.5, -.2), ncol=2)
fig.savefig(ASSETS / "bildirilen-kusurlu-ornek-esik.png", dpi=165)
plt.close(fig)
(ASSETS / "bildirilen-kusurlu-ornek-esik.json").write_text(
    json.dumps({"image": filename, "actual_label": "AK",
                "values": data, "source": "checkpoint test_results.csv and training.json"},
               ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(data, ensure_ascii=False, indent=2))
