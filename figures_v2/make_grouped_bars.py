"""Report Figure 13, redrawn from the saved classification.csv (no model runs)."""
import csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "svg.fonttype": "path",
                     "axes.spines.top": False, "axes.spines.right": False})
R = list(csv.DictReader(open(OUT.parent / "outputs/experiments/grouped_20261213/classification.csv", encoding="utf-8-sig")))
M = [("frozen", "Frozen\nResNet18"), ("resnet18", "Fine-tuned\nResNet18"), ("efficientnet_b0", "Fine-tuned\nEfficientNet-B0"),
     ("mobilenet_v3_small", "Fine-tuned\nMobileNetV3-S"), ("background", "Background\nstrip only")]
def mean(m, k): return float(next(r for r in R if r["model"] == m and r["seed"] == "mean")[k])
def seeds(m, k): return [float(r[k]) for r in R if r["model"] == m and r["seed"].isdigit()]

fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8.4))
for i, (m, _) in enumerate(M):
    for dx, k, c in ((-.2, "val_auc", "#cbd5e1"), (.2, "test_auc", "#60a5fa")):
        v = mean(m, k); a.bar(i + dx, v, .38, color=c, label=("Validation AUROC" if k == "val_auc" else "Test AUROC") if i == 0 else None)
        a.text(i + dx, 1.035, f"{v:.3f}", ha="center", fontsize=9.5)
    v = 100 * mean(m, "balanced_accuracy"); b.bar(i, v, .55, color="#f87171" if m == "background" else "#60a5fa")
    b.text(i, 103, f"{v:.1f}%", ha="center", fontsize=10.5)
    for ax, k, dx, s in ((a, "test_auc", .2, 1), (b, "balanced_accuracy", 0, 100)):
        for j, x in enumerate(seeds(m, k)):
            ax.plot(i + dx + (j - 1) * .08, s * x, "o", color="#0f172a", ms=4.5, label="Single seeds (42, 43, 44)" if ax is a and i == 1 and j == 0 else None)
a.set_ylim(.5, 1.09); b.set_ylim(50, 110)
a.set_title("A. Validation and test AUROC (axis starts at 0.5)", loc="left", fontweight="bold")
b.set_title("B. Test balanced accuracy (axis starts at 50%)", loc="left", fontweight="bold")
b.set_ylabel("Balanced accuracy (%)"); a.set_ylabel("AUROC")
for ax in (a, b):
    ax.set_xticks(range(len(M)), [n for _, n in M], fontsize=10); ax.grid(axis="y", ls="--", alpha=.25); ax.set_axisbelow(True)
a.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, frameon=False, fontsize=10)
fig.tight_layout(h_pad=2.2)
fig.savefig(OUT / "figure13b_grouped_bars.svg"); fig.savefig(OUT / "figure13b_grouped_bars.png", dpi=200)
