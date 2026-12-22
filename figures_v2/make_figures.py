"""Redraw report figures 6, 7, 8, 10, 12, 13 as SVG from saved records (no model is run).
Sized for a 16 cm text column, so font sizes are the printed sizes."""
import csv, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
OUT = Path(__file__).resolve().parent
EXP = O / "experiments"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.5, "svg.fonttype": "path",
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 8.5,
                     "axes.grid": True, "grid.alpha": .25})
BLUE, TEAL, ORANGE, RED, PURPLE, GREY = "#1a5fb4", "#149080", "#d9641e", "#c0353f", "#7c3fa8", "#6b7280"
W = 6.3

def js(p): return json.load(open(p, encoding="utf-8-sig"))
def rows(p): return list(csv.DictReader(open(p, encoding="utf-8-sig")))

def save(fig, name):
    fig.savefig(OUT / f"{name}.svg"); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)

def matrix(ax, m, labels, title, sub="", ylabels=None, cell=14):
    n = len(labels)
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([i + .5 for i in range(n)], labels, fontweight="bold")
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
    totals = [sum(r) for r in m]
    ax.set_yticks([i + .5 for i in range(n)],
                  [f"{l}\n(n={t:g})" for l, t in zip(ylabels or labels, totals)])
    for i in range(n):
        for j in range(n):
            v = m[i][j]; r = v / totals[i]
            base = (0.09, 0.31, 0.57) if i == j else (0.73, 0.2, 0.18)
            w = 0 if v == 0 else .15 + .85 * r
            col = tuple(0.97 + (c - 0.97) * w for c in base)
            ax.add_patch(Rectangle((j + .01, i + .01), .98, .98, color=col))
            tc = "white" if w > .6 else "#0f172a"
            txt = f"{v:g}" if float(v).is_integer() else f"{v:.1f}"
            ax.text(j + .5, i + .40, txt, ha="center", va="center", fontsize=cell, fontweight="bold", color=tc)
            ax.text(j + .5, i + .74, f"{100 * r:.1f}%", ha="center", va="center", fontsize=8.5, color=tc)
    ax.set_title(title, pad=30 if sub else 20, fontsize=10.5)
    if sub: ax.annotate(sub, (0, 1), xytext=(0, 18), xycoords="axes fraction",
                        textcoords="offset points", fontsize=8.5, color=GREY)

# ---------- Figure 6
def fig6():
    t = rows(EXP / "epochs_5_10_30_fixed_lr_20261025/checkpoints/epoch_030/test_results.csv")
    c = [[sum(int(x["true_label"]) == a and (x["predicted_label"] != "normal") == bool(b) for x in t)
          for b in (0, 1)] for a in (0, 1)]
    assert c == [[95, 3], [5, 259]], c
    m = js(O / "analysis/supersimplenet_types/20261103_014049_368823/metrics_summary.json")["metrics"]
    fig = plt.figure(figsize=(W, 8.8))
    g = fig.add_gridspec(3, 1, height_ratios=[1, 1.15, 1.15], left=.2, right=.97, top=.91, bottom=.015, hspace=.55)
    matrix(fig.add_subplot(g[0]), c, ["Normal", "Defective"],
           "A. Stage 1 anomaly detector (n = 362)", "Epoch 30, threshold 0.10847")
    for i, (key, title, sub) in enumerate([
            ("validation", "B. Stage 2 type classifier, validation (n = 53)", "Epoch 16 selected, 50/53 correct"),
            ("test", "C. Stage 2 type classifier, exploratory test (n = 53)", "Epoch 16, 51/53 correct")]):
        matrix(fig.add_subplot(g[i + 1]), m[key]["confusion_matrix"], ["Pit", "Scratch", "Contam."], title, sub)
    save(fig, "figure06_public_confusion")

def auc(y, s):
    p = [b for a, b in zip(y, s) if a]; n = [b for a, b in zip(y, s) if not a]
    return sum((a > b) + .5 * (a == b) for a in p for b in n) / (len(p) * len(n))

# ---------- Figure 7
def fig7():
    fig, ax = plt.subplots(3, 1, figsize=(W, 8.8))
    d = EXP / "epochs_5_10_30_fixed_lr_20261025"
    h = js(d / "history.json"); e = [x["epoch"] for x in h]
    a = ax[0]
    a.plot(e, [x["mean_loss"] for x in h], color=BLUE, label="Total train loss")
    a.plot(e, [x["segmentation_loss"] for x in h], "--", color=TEAL, label="Segmentation loss")
    a.plot(e, [x["classification_loss"] for x in h], ":", color=ORANGE, label="Classification loss")
    cmp_ = js(d / "comparison.json")
    a.plot([x["epoch"] for x in cmp_], [x["image_auroc"] for x in cmp_], "o-", color=RED, label="Test image AUROC")
    a.axvline(4, ls="--", color=GREY, lw=1); a.text(4.3, 1.2, "LR × 0.4", fontsize=8.5, color=GREY)
    a.set_title("A. Public detector, normal-only training (30 epochs)"); a.legend(loc="center right")
    h = js(EXP / "supersimplenet_types/20261103_014049_368823/model.json")["history"]
    e = [x["epoch"] for x in h]; a = ax[1]
    a.plot(e, [x["mean_loss"] for x in h], color=BLUE, label="Total train loss")
    a.plot(e, [x["validation_cross_entropy"] for x in h], "o--", ms=3, color=RED, label="Validation cross-entropy")
    a.plot(e, [x["online_augmented_train_accuracy"] for x in h], ":", color=GREY, label="Train accuracy (0–1)")
    a.plot(e, [x["validation_macro_f1"] for x in h], "o-", ms=3, color=TEAL, label="Validation macro F1")
    a.axvline(16, ls="--", color=PURPLE, lw=1); a.text(15.7, 1.6, "Selected: epoch 16", ha="right", fontsize=8.5, color=PURPLE)
    a.set_title("B. Defect-type classifier (24 epochs)"); a.legend(loc="upper right")
    a = ax[2]
    for folder, name, c1, c2, st in (("rampa_epoch_karsilastirmasi_20261211", "Full frame", BLUE, ORANGE, "-"),
                                     ("rampa_kirpim_egitim_20261211", "Cropped cap", TEAL, PURPLE, "--")):
        h = js(EXP / folder / "results.json")["history"]
        a.plot([x["epoch"] for x in h], [x["mean_loss"] for x in h], "o" + st, ms=4, color=c1, label=f"{name}: train loss")
        s = [x for x in rows(EXP / folder / "scores.csv") if x["split"] == "validation"]
        eps = sorted({int(x["checkpoint"]) for x in s})
        a.plot(eps, [auc([int(x["label"]) for x in s if int(x["checkpoint"]) == k],
                         [float(x["score"]) for x in s if int(x["checkpoint"]) == k]) for k in eps],
               "o" + st, ms=4, color=c2, label=f"{name}: validation AUROC")
    a.set_ylim(.2, 1.75); a.set_title("C. Local ramp continuation (10 epochs)"); a.legend(loc="upper center", ncol=2)
    for a, l in zip(ax, ["Loss / AUROC", "Loss / score", "Loss / AUROC"]):
        a.set_xlabel("Epoch"); a.set_ylabel(l)
    fig.tight_layout(h_pad=1.5); save(fig, "figure07_training_curves")

# ---------- Figure 8
def fig8():
    panels = [("A. Public detector, unadapted", "threshold 0.10847", [[0, 23], [0, 37]]),
              ("B. Adapted, cap surface", "threshold 1.223", [[23, 0], [26, 11]]),
              ("C. OpenCV CIELAB rule", "threshold 988.8 px²", [[22, 1], [24, 13]]),
              ("D. ResNet18, default", "threshold 0.500", [[18, 5], [12, 25]]),
              ("E. ResNet18, calibrated", "threshold 0.850", [[21, 2], [16, 21]]),
              ("F. Combined OR rule", "B or E", [[21, 2], [13, 24]])]
    fig, ax = plt.subplots(3, 2, figsize=(W, 8.4))
    for a, (t, s, m) in zip(ax.flat, panels):
        matrix(a, m, ["Normal", "Defect"], t, s)
    fig.subplots_adjust(left=.11, right=.985, top=.91, bottom=.015, hspace=.5, wspace=.33)
    save(fig, "figure08_pilot_confusion")

# ---------- Figure 10
def curves(y, s):
    P = sum(y); N = len(y) - P; fpr, tpr, rec, pre = [0], [0], [0], []
    for t in sorted(set(s), reverse=True):
        tp = sum(a and b >= t for a, b in zip(y, s)); fp = sum((not a) and b >= t for a, b in zip(y, s))
        fpr.append(fp / N); tpr.append(tp / P); rec.append(tp / P); pre.append(tp / (tp + fp))
    ap = sum((rec[i] - rec[i - 1]) * pre[i - 1] for i in range(1, len(rec)))
    return fpr, tpr, rec, [pre[0]] + pre, ap

def fig10():
    r = [x for x in js(O / "Rapor_4_Goruntu_ID_Etiketleri.json")["kayitlar"] if x["deney_grubu"] == "rampa_pilotu_test"]
    y = [x["gercek_etiket"] == "kusurlu" for x in r]; assert (len(y), sum(y)) == (60, 37)
    def col(k): return [x["model_sonuclari"][k]["skor"] for x in r]
    std = {x["image_path"]: float(x["score"]) for x in rows(EXP / "rampa_epoch_karsilastirmasi_20261211/scores.csv")
           if x["split"] == "holdout" and x["checkpoint"] == "10"}
    series = [("ResNet18 + logistic regression", col("resnet18_050"), BLUE, .788),
              ("Adapted SSN, cap surface", col("ssn_kapak_yuzeyi"), TEAL, .761),
              ("Adapted SSN, full frame", col("ssn_tum_kare"), ORANGE, .700),
              ("Adapted SSN, standard score", [std[x["dosya_yolu"].split("kapak_veri/")[1]] for x in r], GREY, .549)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 8.8))
    for name, s, c, expected in series:
        fpr, tpr, rec, pre, ap = curves(y, s); v = auc(y, s)
        assert abs(v - expected) < .0015, (name, v)
        a.step(fpr, tpr, where="post", color=c, lw=1.7, label=f"{name} (AUROC {v:.3f}, AP {ap:.3f})")
        b.step(rec, pre, where="pre", color=c, lw=1.7)
    a.plot([0, 1], [0, 1], "--", color=GREY, lw=1); b.axhline(37 / 60, ls="--", color=GREY, lw=1)
    # operating points: (label, TP, FP, marker, colour, filled)
    for name, tp, fp, m, c, f in [("Combined OR", 24, 2, "D", PURPLE, True), ("ResNet18 0.850", 21, 2, "o", BLUE, True),
                                  ("ResNet18 0.500", 25, 5, "o", BLUE, False), ("Cap surface 1.223", 11, 0, "s", TEAL, True),
                                  ("Unadapted detector", 37, 23, "X", RED, True)]:
        kw = dict(marker=m, s=55, color=c if f else "white", edgecolor=c, zorder=5, clip_on=False)
        a.scatter(fp / 23, tp / 37, label=name, **kw); b.scatter(tp / 37, tp / (tp + fp), **kw)
    a.set_title("A. ROC curve"); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate (recall)")
    b.set_title("B. Precision–recall curve"); b.set_xlabel("Recall"); b.set_ylabel("Precision")
    a.set_xlim(0, 1); a.set_ylim(0, 1.02); b.set_xlim(0, 1); b.set_ylim(.4, 1.03)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .14, 1, 1), h_pad=2); save(fig, "figure10_roc_pr")

# ---------- Figure 12
def fig12():
    d = EXP / "grouped_20261213"
    run = {m: [js(d / f"{m}_{s}.json") for s in (42, 43, 44)]
           for m in ("efficientnet_b0", "mobilenet_v3_small", "resnet18")}
    mean = lambda m: [[sum(x["cm"][i][j] for x in run[m]) / 3 for j in (0, 1)] for i in (0, 1)]
    fig, ax = plt.subplots(5, 2, figsize=(W, 8.9))
    cells = []
    for m, name in (("efficientnet_b0", "EfficientNet-B0"), ("mobilenet_v3_small", "MobileNetV3-S")):
        cells += [(x["cm"], f"{name}, seed {s}", f"AUROC {x['auc']:.3f}") for s, x in zip((42, 43, 44), run[m])]
        cells.append((mean(m), f"{name}, mean", f"AUROC {sum(x['auc'] for x in run[m]) / 3:.3f}"))
    cells.append((mean("resnet18"), "Fine-tuned ResNet18, mean",
                  f"AUROC {sum(x['auc'] for x in run['resnet18']) / 3:.3f}"))
    bg = js(d / "background.json")
    cells.append((bg["cm"], "Background strip only", f"No cap pixels, AUROC {bg['auc']:.3f}"))
    for a, (m, t, s) in zip(ax.flat, cells):
        matrix(a, m, ["Normal", "Defect"], t, s, cell=12)
    fig.subplots_adjust(left=.11, right=.985, top=.93, bottom=.008, hspace=.85, wspace=.33)
    save(fig, "figure12a_grouped_confusion")
    fig, a = plt.subplots(figsize=(W, 3.6))
    for m, name, c in (("efficientnet_b0", "EfficientNet-B0", BLUE), ("resnet18", "ResNet18", TEAL),
                       ("mobilenet_v3_small", "MobileNetV3-Small", ORANGE)):
        v = [x["validation_auc"] for x in run[m]]
        for one in v: a.plot(range(1, 9), one, ":", color=c, alpha=.45, lw=.9)
        a.plot(range(1, 9), [sum(z) / 3 for z in zip(*v)], "o-", color=c, ms=4, label=f"{name}, 3-seed mean")
    a.set_xlabel("Fine-tuning epoch"); a.set_ylabel("Validation AUROC"); a.legend(loc="lower right")
    a.set_title("Validation AUROC by epoch (dotted: single seeds)")
    fig.tight_layout(); save(fig, "figure12b_grouped_auroc")

# ---------- Figure 13
def pct(v, q):
    v = sorted(v); k = (len(v) - 1) * q; i = int(k)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i)

def fig13():
    f = lambda x, k: float(x[k] or 0)
    ev = [x for x in rows(O / "live_events.csv") if x["event_at"].startswith("2026-12-10") and x["total_ms"] and x["command"]]
    assert len(ev) == 617, len(ev)
    load = [x for x in ev if f(x, "model_load_ms") > 0]
    ready = [x for x in ev if not f(x, "model_load_ms") > 0]
    groups = [("First-frame pass", [x for x in ready if f(x, "retry_wait_ms") == 0]),
              ("Repeated capture", [x for x in ready if f(x, "retry_wait_ms") > 0]),
              ("Includes model load", load)]
    assert [len(g) for _, g in groups] == [361, 251, 5]
    total = sum(f(x, "total_ms") for x in ev)
    part = lambda *k: 100 * sum(f(x, j) for x in ev for j in k) / total
    share = [("Retry waits", part("retry_wait_ms")), ("Frame wait and cap check", part("frame_wait_ms", "cap_check_ms")),
             ("Model inference", part("model_decision_ms")), ("Model loading", part("model_load_ms"))]
    share.append(("Other", 100 - sum(v for _, v in share)))
    assert abs(share[0][1] - 82.1) < .1 and abs(share[2][1] - 3.1) < .1, share
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 7), height_ratios=[1.35, 1])
    for i, (n, g) in enumerate(groups):
        t = [f(x, "total_ms") / 1000 for x in g]; med, p95 = pct(t, .5), pct(t, .95)
        a.bar(i, med, .55, color=[BLUE, ORANGE, PURPLE][i])
        a.errorbar(i, med, yerr=[[0], [p95 - med]], color="#1f2937", capsize=6)
        a.text(i, p95 * 1.3, f"median {med:.3f} s\nP95 {p95:.3f} s", ha="center", va="bottom", fontsize=9)
    a.set_yscale("log"); a.set_ylim(.1, 600)
    a.set_xticks(range(3), [f"{n}\n(n = {len(g)})" for n, g in groups])
    a.set_ylabel("Trigger-to-decision time (s, log)"); a.set_title("A. Median and P95 latency by group")
    for i, (n, v) in enumerate(share):
        b.barh(i, v, .6, color=[ORANGE, BLUE, TEAL, PURPLE, GREY][i])
        b.text(v + 1, i, f"{v:.1f}%", va="center")
    b.set_yticks(range(5), [n for n, _ in share]); b.invert_yaxis(); b.set_xlim(0, 95)
    b.set_xlabel("Share of total logged time (%)"); b.set_title(f"B. Where the time went (total {total / 1000:,.1f} s)")
    fig.tight_layout(h_pad=2); save(fig, "figure13_latency")

for name in sys.argv[1:] or ["6", "7", "8", "10", "12", "13"]:
    globals()["fig" + name](); print("ok", name)
