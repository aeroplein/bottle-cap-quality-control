"""Write the SSN type training curves and local comparison beside its figures."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args()
    source, analysis = args.source.resolve(), args.analysis.resolve()
    manifest = json.loads((source / "model.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Training must be completed")
    analysis.mkdir(parents=True, exist_ok=True)
    old = json.loads((PROJECT / "outputs/defect_type_classifier/model.json").read_text(encoding="utf-8"))
    history = manifest["history"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    epochs = [row["epoch"] for row in history]
    for key, label, color in (("mean_loss", "Toplam", "#246a91"),
                              ("segmentation_loss", "Segmentasyon", "#647684"),
                              ("classification_loss", "Tür sınıflandırması", "#c47820")):
        axes[0].plot(epochs, [row[key] for row in history], label=label, color=color)
    axes[0].set(title="Eğitim kayıpları", xlabel="Epoch", ylabel="Ortalama batch kaybı")
    for key, label, color, style in (("online_augmented_train_accuracy", "Eğitim accuracy · artırılmış veri", "#647684", "--"),
                                     ("validation_accuracy", "Doğrulama accuracy", "#246a91", "-"),
                                     ("validation_macro_f1", "Doğrulama macro F1", "#c47820", ":")):
        axes[1].plot(epochs, [row[key] * 100 for row in history], style, label=label, color=color)
    axes[1].set(title="Tür ayrımı ve doğrulama", xlabel="Epoch", ylabel="Accuracy / F1 (%)", ylim=(0, 107))
    for ax in axes:
        ax.axvline(manifest["best_epoch"], color="#343e48", linestyle=":", label=f"Seçilen epoch: {manifest['best_epoch']}")
        ax.grid(alpha=0.18); ax.legend(frameon=False, fontsize=9); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SuperSimpleNet · Çok sınıflı tür uyarlaması", fontsize=17, fontweight="bold")
    fig.text(0.5, 0.025, "Kayıt seçimi: doğrulama macro F1, eşitlikte çapraz entropi · Test seçimde kullanılmadı", ha="center", fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.18, top=0.82, wspace=0.27)
    for suffix in ("png", "svg"):
        fig.savefig(analysis / f"training_history.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    lines = ["# SuperSimpleNet ile kusur türü sınıflandırması", "",
             "Ana normal/kusurlu SuperSimpleNet korunur; kusurlu karardan sonra ayrı SuperSimpleNet tür uyarlaması çalışır.", "",
             "## Mimari ve eğitim", "",
             "Resmî özellik çıkarıcı, adaptör, segmentasyon ve karar modülleri kullanıldı. Son ikili katman üç sınıflı katmanla değiştirildi. ImageNet özellik çıkarıcısı donuk; görev katmanları yeni başlatıldı. Gerçek maskeler için focal + truncated L1 segmentasyon kaybı, gerçek tür etiketleri için sınıf ağırlıklı çapraz entropi kullanıldı. Tür kolunda sentetik anomali üretimi kapalı. Bu, makalenin resmî çok sınıflı bir sürümü/benchmark sonucu değildir.", "",
             "RGB'den kapak ön planı bulunur; kapak dışı siyahlaştırılır, %4 marjlı kare kırpılır ve 256×256'ya ölçeklenir. Aynı ön işlem eğitimde ve tahminde uygulanır. GT maskeleri ön plan/kırpma sınırını belirlemez; yalnız kayıp ve kapsam kontrolünde kullanılır. Eğitimde görüntü ve maske birlikte çevrilir.", "",
             f"En fazla {manifest['max_epochs']} epoch; {manifest['trained_epochs']} epoch çalıştı. Seçilen kayıt: **epoch {manifest['best_epoch']}**. Seçim yalnız doğrulama macro F1 ve eşitlikte çapraz entropiye dayalıdır.", "",
             "## Ölçülen yerel sonuçlar", "",
             "| Bölüm | Görüntü | Accuracy | Macro F1 |", "|---|---:|---:|---:|"]
    for name, label in (("train", "Eğitim"), ("validation", "Doğrulama"), ("test", "Keşif testi")):
        row = manifest["metrics"][name]
        lines.append(f"| {label} | {row['images']} | %{row['accuracy']*100:.2f} | {row['macro_f1']:.4f} |")
    lines += ["", "![Performans özeti](performance_overview.png)", "", "![Eğitim geçmişi](training_history.png)", "",
              "## Önceki doğrusal modele göre", "",
              "| Model | Doğrulama accuracy | Doğrulama F1 | Keşif testi accuracy | Keşif testi F1 |", "|---|---:|---:|---:|---:|"]
    for model, label in ((old, "Eski: ImageNet özellikleri + doğrusal model"), (manifest, "Yeni: SuperSimpleNet tür uyarlaması")):
        val, test = model["metrics"]["validation"], model["metrics"]["test"]
        lines.append(f"| {label} | %{val['accuracy']*100:.2f} | {val['macro_f1']:.4f} | %{test['accuracy']*100:.2f} | {test['macro_f1']:.4f} |")
    lines += ["", "Ayrım aynıdır; mimari, maskeli eğitim, görüntü artırma ve ön işlem birlikte değişti. Fark yalnız SuperSimpleNet mimarisine atfedilemez. Daha önce incelenmiş 157/53/53 ayrımı yerel geliştirme/keşif kapsamındadır; bağımsız son test değildir. QS tek örnek nedeniyle kapsam dışında; bilinmeyen tür reddi yok. Bu deney, overfit'in veya çekim oturumu yanlılığının giderildiğini kanıtlamaz.", "",
              f"Eğitim dosyaları: `{source}`. Eski anomali checkpoint/eşikleri, eski doğrusal tür modeli ve ayrımların SHA-256 değerleri korundu.", "",
              "## Yeniden üretim", "", "```powershell",
              "& '.venv_gpu/Scripts/python.exe' supersimplenet_types.py train --epochs 30 --patience 8",
              "& '.venv_gpu/Scripts/python.exe' experiments/visualize_defect_types.py", "```", ""]
    background_path = analysis / "background_verification.json"
    if background_path.is_file():
        background = json.loads(background_path.read_text(encoding="utf-8"))
        lines += ["## Arka plan standardizasyonu kontrolü", "",
                  f"Aynı {background['images']} test görüntüsünde orijinal giriş accuracy %{background['accuracy']['original']*100:.2f}; köşeler siyahken %{background['accuracy']['corners_black']*100:.2f}; kapak dışı siyahken %{background['accuracy']['outside_cap_black']*100:.2f}.",
                  f"Üç müdahale sonrası standartlaştırılmış girişlerin {background['identical_standardized_inputs']}/{background['images']} tanesi piksel düzeyinde aynı kaldı. Bu, yalnız bu iki arka plan müdahalesi için kontroldür; yeni ışık, kamera veya çekim oturumuna genelleme anlamına gelmez.", ""]
        lines += ["Bu kontrol doğal görüntü çözünürlüğünde, yeni ön işlemin ön plan/marj kuralıyla yapılır; önceki doğrusal modelin RGB256 müdahalesinin birebir tekrarı değildir. Ön işlemin zaten sildiği alanlar için değişmezliği doğrular.", ""]
    (analysis / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"summary": str(analysis / "README.md")}, indent=2))


if __name__ == "__main__":
    main()
