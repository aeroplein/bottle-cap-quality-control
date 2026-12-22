"""Render locally measured checkpoint comparisons; safe to rerun as results arrive."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/experiments/epochs_5_10_30_fixed_lr_20261025"
ASSETS = ROOT / "ders-notu-ekleri"
history = json.loads((RUN / "history.json").read_text())
results = json.loads((RUN / "comparison.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
blue, orange, grey = "#267caa", "#cf8524", "#737b83"

fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
epochs = [r["epoch"] for r in history]
for key, label, color, style in [
    ("mean_loss", "Toplam kayıp", blue, "-"),
    ("segmentation_loss", "Konum kaybı", grey, "--"),
    ("classification_loss", "Görüntü kaybı", orange, ":"),
]:
    ax.plot(epochs, [r[key] for r in history], label=label, color=color, ls=style)
for r in results:
    h = next(h for h in history if h["epoch"] == r["epoch"])
    ax.scatter(h["epoch"], h["mean_loss"], color=blue)
    ax.annotate(f'{h["epoch"]}: {h["mean_loss"]:.4f}',
                (h["epoch"], h["mean_loss"]), xytext=(0, 13),
                textcoords="offset points", ha="center")
ax.set(xlabel="Epoch: 355 eğitim görüntüsü üzerinden geçiş sayısı",
       ylabel="Batch başına ortalama kayıp (birimsiz)", ylim=(0, 1.4),
       xlim=(0, 31), title="Aynı başlangıç ve sabit öğrenme oranı takvimiyle eğitim")
ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.grid(alpha=.18)
ax.legend(frameon=False)
fig.savefig(ASSETS / "epoch-5-10-30-kayip.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
x = np.arange(len(results)); labels = [str(r["epoch"]) for r in results]
for key, label, color, marker in [
    ("image_auroc", "Görüntü AUROC", blue, "o"),
    ("pixel_auroc_resized_256", "Piksel AUROC", grey, "s"),
]:
    values = [r[key] for r in results]
    axes[0].scatter(x, values, marker=marker, color=color, label=label)
    for a, b in zip(x, values):
        axes[0].annotate(f"{b:.4f}", (a, b), xytext=(0, 14 if key == "image_auroc" else -22),
                         textcoords="offset points", ha="center")
axes[0].set(xticks=x, xticklabels=labels, xlabel="Kaydedilen epoch",
            ylabel="AUROC (0–1, birimsiz)", ylim=(0, 1.12), xlim=(-.3, len(results)-.7),
            title="Skorların normal / kusurlu ayrımı")
axes[0].legend(frameon=False, loc="lower left"); axes[0].grid(alpha=.18)
tp = [r["confusion_matrix_tn_fp_fn_tp"][3] for r in results]
fn = [r["confusion_matrix_tn_fp_fn_tp"][2] for r in results]
axes[1].barh(x, tp, color=blue, label="Yakalanan kusur")
axes[1].barh(x, fn, left=tp, color="#e1e4e8", edgecolor=grey,
             hatch="//", label="Kaçırılan kusur")
for i, r in enumerate(results):
    tn, fp, missed, caught = r["confusion_matrix_tn_fp_fn_tp"]
    axes[1].text(5, i, f"Yakalanan {caught} / Kaçırılan {missed}", va="center",
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": .94})
    axes[1].text(0, i + .35, f"98 normalde yanlış alarm: {fp}", fontsize=9)
axes[1].set(yticks=x, yticklabels=[f"{s} epoch" for s in labels],
            xlim=(0, 264), xlabel="Gerçek kusurlu fotoğraf sayısı (toplam 264)",
            title="Normal doğrulamanın %99 kantil eşiğinde karar")
axes[1].invert_yaxis(); axes[1].legend(frameon=False, loc="lower center",
                                       bbox_to_anchor=(.5, - .34), ncol=2)
fig.savefig(ASSETS / "epoch-5-10-30-sonuc.png", dpi=160)
plt.close(fig)

summary = []
fig, axes = plt.subplots(1, len(results), figsize=(12, 4), squeeze=False,
                         sharex=True, sharey=True, layout="constrained")
bins = np.linspace(0, 1, 26)
for r in results:
    directory = RUN / "checkpoints" / f'epoch_{r["epoch"]:03}'
    rows = list(csv.DictReader((directory / "test_results.csv").open(newline="", encoding="utf-8")))
    assert len(rows) == 362
    normal = [float(v["score"]) for v in rows if v["true_label"] == "0"]
    bad = [float(v["score"]) for v in rows if v["true_label"] == "1"]
    observed = [0, 0, 0, 0]
    for v in rows:
        truth = int(v["true_label"])
        pred = int(float(v["score"]) >= r["threshold"])
        observed[truth * 2 + pred] += 1
    assert observed == r["confusion_matrix_tn_fp_fn_tp"]
    ax = axes[0, len(summary)]
    for values, label, color, style in [(normal, "Normal (98)", blue, "-"),
                                       (bad, "Kusurlu (264)", orange, "--")]:
        counts, _ = np.histogram(values, bins=bins)
        ax.stairs(counts * 100 / len(values), bins, label=label, color=color, ls=style)
    ax.axvline(r["threshold"], color=grey, ls=":", label=f'Eşik {r["threshold"]:.4f}')
    ax.set(title=f'{r["epoch"]} epoch', xlabel="Görüntü anomali skoru (birimsiz)",
           xlim=(0, 1), ylim=(0, 80))
    ax.grid(alpha=.18); ax.legend(frameon=False, fontsize=9)
    summary.append({**r, "normal_median": float(np.median(normal)),
                    "anomalous_median": float(np.median(bad)),
                    "epoch_loss": history[r["epoch"] - 1]["mean_loss"]})
axes[0, 0].set_ylabel("Kendi grubundaki fotoğrafların yüzdesi (%)")
fig.savefig(ASSETS / "epoch-5-10-30-skorlar.png", dpi=160)
plt.close(fig)
(ASSETS / "epoch-5-10-30-ozet.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps([{k: r[k] for k in ["epoch", "epoch_loss", "image_auroc", "recall", "f1", "confusion_matrix_tn_fp_fn_tp", "normal_median", "anomalous_median"]} for r in summary], indent=2))
