"""Create the audit handoff from completed diagnostic records, without new fits."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def pct(value):
    return f"%{value * 100:.2f}".replace(".", ",")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    background = json.loads((output / "background_interventions.json").read_text(encoding="utf-8"))
    corners = json.loads((output / "corner_mask_coverage.json").read_text(encoding="utf-8"))
    assert audit["status"] == "completed" and audit["existing_artifacts_unchanged"] and background["model_unchanged"]
    scores = audit["saved_model_scores"]
    robust = audit["robustness"]
    cv = robust["cv_summary"]["validation"]
    blocked = robust["chronology_diagnostics"]
    probes = robust["diagnostic_baselines"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.7))
    series = [
        (["Rastgele grup CV\n15 fold, geliştirme", "Son %20 zaman\n42 görüntü", "İlk %20 zaman\n42 görüntü"],
         [cv["accuracy"]["mean"], blocked[0]["validation"]["accuracy"], blocked[1]["validation"]["accuracy"]],
         "Bölme değiştiğinde accuracy"),
        (["Orijinal\ngörüntü", "Köşeler\nsiyah", "Kapak dışı\nsiyah"],
         [background["metrics"]["test"][name]["accuracy"] for name in ("original", "corners_black", "outside_cap_black")],
         "Aynı model · aynı 53 test görüntüsü"),
        (["Tam görüntü\nmevcut model", "Yalnız köşeler\nayrı tanılama", "Yalnız zaman\nayrı tanılama"],
         [scores["test"]["accuracy"], probes["corner_pixels_only_NOT_guaranteed_pure_background"]["test"]["accuracy"],
          probes["timestamp_only_NOT_a_model_input"]["test"]["accuracy"]],
         "Kusur dışı ipucu tanılaması · test n=53")]
    for ax, (labels, values, title) in zip(axes, series):
        bars = ax.bar(range(len(labels)), np.array(values) * 100,
                      color=["#246a91", "#9a782c", "#c47820"], width=0.65)
        ax.bar_label(bars, labels=[pct(value) for value in values], padding=7, fontsize=12)
        ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(0, 113), yticks=[0, 20, 40, 60, 80, 100],
               ylabel="Accuracy (%)", title=title)
        ax.grid(axis="y", alpha=0.18); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].axhline(25 / 53 * 100, color="#647684", ls="--", lw=1)
    axes[2].text(1, 25 / 53 * 100 + 2, "Çoğunluk tahmini: %47,17", ha="center", fontsize=9, color="#526270")
    fig.suptitle("Kusur türü · Sızıntı ve genelleme incelemesi", fontsize=20, fontweight="bold", y=0.97)
    fig.text(0.5, 0.08, "AK / HS / ZW · Yerel keşif verisi · Soldaki kontroller farklı geliştirme bölmeleri kullanır.",
             ha="center", fontsize=11)
    fig.text(0.5, 0.035, "Zaman gerçek modele girmez. Arka plan müdahalesi dağılımı değiştirir; tek başına nedensellik kanıtı değildir.",
             ha="center", fontsize=10, color="#526270")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.81, bottom=0.24, wspace=0.30)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"audit_overview.{suffix}", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    lines = ["# Kusur türü: veri sızıntısı ve overfit incelemesi", "",
             "**Karar: yerel keşif sonuçları sınırlamalarla kullanılabilir; saha/genel başarı iddiası için değerlendirme tasarımı yenilenmeli.**",
             "Model, eşik, eski ayrımlar ve eski sonuçlar değiştirilmedi. Bu inceleme tür modelini ve özgün anomali ayrımındaki birebir kopyaları kapsar; ana anomali modelinin eğitim ezberlemesini bütünüyle denetlemez.", "",
             "![İnceleme özeti](audit_overview.png)", "",
             "## Doğrudan sızıntı kontrolleri", "",
             "| Kontrol | Gözlenen sonuç | Sınır |", "|---|---|---|",
             "| Tür modelinde bölüm kesişimi | Yol ve kayıtlı nesne kimliğinde 0 | Klasör kimliği dışında fiziksel kimlik kaydı yok |",
             "| Birebir kopya dosya/piksel | 263 tür görüntüsünde ve 756 özgün C1 görüntüsünde bölümler arası 0 | SHA-256; özgün RGB ve RGB256 içerikleri de kontrol edildi |",
             "| Görsel benzerlik | pHash<=6 adaylarında en yüksek SSIM 0,9598; SSIM>=0,99 aday yok | Tüm görsel eşdeğerlikleri veya yeniden çekilmiş aynı kapağı dışlamaz |",
             "| Modele verilen bilgi | RGB pikselleri | Dosya adı, zaman, klasör kodu, nesne kimliği ve maske girmez |",
             "| Ölçekleyici/öğrenme | Yeni eğitim bölümüne uyduruluyor; kod ve sayısal yeniden hesap tutarlı | GPU yeniden üretiminde mutlak tolerans 2e-5; bit düzeyinde eşitlik değil |",
             "| Önceki testin yeniden kullanımı | 263/263 tür görüntüsü eski anomali testinden | Yeni tür ayrımı kendi içinde ayrık; eski havuz bağımsız uçtan uca son test olarak kullanılamaz |", "",
             "## Overfit ve bölme duyarlılığı", "",
             "| Kontrol | Accuracy | Macro F1 | Kapsam |", "|---|---:|---:|---|"]
    for name, label in (("train", "Mevcut model: eğitim"), ("validation", "Mevcut model: doğrulama"), ("test", "Mevcut model: keşif testi")):
        row = scores[name]
        lines.append(f"| {label} | {pct(row['accuracy'])} | {row['macro_f1']:.4f} | n={row['images']} |")
    lines.append(f"| Nesne gruplu 5-fold × 3 seed ortalaması | {pct(cv['accuracy']['mean'])} | {cv['macro_f1']['mean']:.4f} | Yalnız geliştirme n=210; eski 53 test hariç |")
    for row, label in zip(blocked, ("Her türün zamanca son %20'si ayrıldı", "Her türün zamanca ilk %20'si ayrıldı")):
        lines.append(f"| {label} | {pct(row['validation']['accuracy'])} | {row['validation']['macro_f1']:.4f} | 168 eğitim / 42 değerlendirme; ayrı tanılama modeli |")
    lines += ["", "CV fold accuracy aralığı %90,48–100; standart sapma 2,73 yüzde puan. Tekrarlanan foldlar aynı örnekleri paylaşır; bu yayılım güven aralığı değildir.",
              "Öğrenme eğrisinde ortalama 42/84/168 eğitim görüntüsüyle doğrulama accuracy'si sırasıyla %86,19 / %92,86 / %96,67; eğitim accuracy'si her üçünde %100. Daha fazla veriyle fark kapanıyor. Rastgele ayrımda ağır ezberleme kanıtı görülmedi, ancak küçük veriyle ezberleme kapasitesi ve koşul değişimine duyarlılık var; overfit kesin dışlanamaz.",
              f"Eğitim etiketleri 10 kez karıştırıldığında ortalama doğrulama accuracy'si {pct(robust['shuffled_training_label_validation']['mean_accuracy'])}. Bu bir kontrol deneyidir; tek başına sızıntısızlığı kanıtlamaz.", "",
              "## Kusur dışı ipuçları ve mevcut modele müdahale", "",
              "| Tanılama | Doğrulama accuracy | Test accuracy | Yorum |", "|---|---:|---:|---|"]
    for key, label in (("timestamp_only_NOT_a_model_input", "Yalnız dosya adındaki çekim zamanı; ayrı ağaç"),
                       ("corner_pixels_only_NOT_guaranteed_pure_background", "Yalnız 4 köşe; ayrı doğrusal model")):
        lines.append(f"| {label} | {pct(probes[key]['validation']['accuracy'])} | {pct(probes[key]['test']['accuracy'])} | Kusur dışı ayırt edici bilgi mevcut |")
    for key, label in (("original", "Mevcut model: orijinal"), ("corners_black", "Mevcut model: dört köşe siyah"),
                       ("outside_cap_black", "Mevcut model: kapak dışı siyah")):
        lines.append(f"| {label} | {pct(background['metrics']['validation'][key]['accuracy'])} | {pct(background['metrics']['test'][key]['accuracy'])} | Aynı görüntüler ve aynı kaydedilmiş model |")
    lines += ["", f"Köşe kontrolündeki {corners['images']} görüntünün hiçbirinde köşe alanında işaretli kusur pikseli bulunmadı. Kapak dışını siyahlaştırma işleminde de 106 doğrulama/test görüntüsünün RGB256 maskelerinde işaretli kusur pikseli kaldırılmadı. Bu, arka planın anlamsız olduğu veya bütün kusur bağlamının korunduğu garantisi değildir.",
              "Yalnız köşe ipuçlarıyla iyi sonuç alınması asıl modelin köşeleri kullandığını kanıtlamaz: köşeler siyahlaştırıldığında asıl modelin 106 kararı da aynı kaldı. Daha geniş kapak dışı müdahalede ise doğrulamada 14, testte 16 karar değişti. Model, arka plan/çekim bağlamı müdahalesine duyarlı. Müdahalenin kendisi de dağılım değişimi oluşturduğu için düşüşü tek bir nedene bağlayamayız.",
              "Zaman değişkeni gerçek modelin girdisi değildir. Zamanla kusur türünün kuvvetli ilişkisi, rastgele bölmenin benzer çekim gruplarını paylaştırdığını ve oturum genellemesi için yetersiz kaldığını gösteren bir tanılamadır.", "",
              "![Arka plan müdahalesi örnekleri](background_intervention_examples.png)", "",
              "## Gerekli sonraki adımlar", "",
              "1. Aynı ışık/arka plan/kamera koşullarında her türden farklı fiziksel kapaklar içeren birden fazla çekim oturumu topla; fiziksel nesne ve oturum kimliklerini sakla.",
              "2. Eğitim ve doğrulamayı nesne/oturum bazında ayır; yeni bir oturumu bağımsız son test olarak kilitle. Mevcut havuzu geliştirme verisi olarak kullan.",
              "3. Kapak odaklı kırpma/arka plan standardizasyonunu eğitim ve çıkarımda aynı şekilde kullanan ayrı bir deney hazırla; seçimi yalnız geliştirme bölümünde yap. Bu incelemedeki müdahale başarıları, bu ön işlemle eğitilmiş yeni modelin başarı tahmini değildir.",
              "4. QS için yeterli, farklı fiziksel örnek ekle; normal/kusurlu kapısını ve tür sonucunu birlikte ölç. Mevcut tür modeli QS/bilinmeyen tür reddi yapmıyor.", "",
              "## Fiziksel kimlik sınırı", "",
              "Kayıtlı grup `NG/<tür>/<S-numarası>` klasörüdür. S numaralarının türler arasında tekrarı tek başına fiziksel kopya kanıtı değildir. [Resmî Real-IAD deney kodunun](https://github.com/Tencent/AnomalyDetection_Real-IAD#3-evaluating) örnek gruplama deseni de kusur kodunu kapsar. Bununla birlikte fiziksel kapağın başka sınıfta yeniden kullanılıp kullanılmadığına dair bağımsız üretim kaydı mevcut değil; bu nokta kesin doğrulanamadı.", "",
              "## Kanıtlar ve yeniden üretim", "",
              "- `audit.json`: metrikler, kopya kontrolleri, CV/öğrenme eğrileri, kaynak özetleri.",
              "- `image_inventory.csv`, `near_duplicate_candidates.csv`: içerik özetleri ve görsel benzerlik adayları.",
              "- `corner_mask_coverage.json/.csv`, `background_interventions.json`, `background_intervention_predictions.csv`: köşe/müdahale kontrolleri.",
              "- `all_saved_model_predictions.csv`, `learning_curve.csv`: eğitim dahil tahminler ve öğrenme eğrisi.",
              "- `overfit_diagnostics.png/.svg`, `audit_overview.png/.svg`: sonuç görselleri.", "",
              "```powershell", "& '.venv_gpu/Scripts/python.exe' experiments/audit_defect_types.py",
              "& '.venv_gpu/Scripts/python.exe' experiments/audit_capture_context.py --output '<yeni_inceleme_klasörü>'",
              "& '.venv_gpu/Scripts/python.exe' experiments/audit_defect_type_background.py --output '<yeni_inceleme_klasörü>'",
              "& '.venv_gpu/Scripts/python.exe' experiments/summarize_defect_type_audit.py --output '<yeni_inceleme_klasörü>'", "```", "",
              "İlk çalışmadaki 1e-6 sayısal eşitlik kontrolü GPU/batch boyutu farklarına hassas kaldı: yeniden çıkarılan eğitim ortalamalarında en büyük fark 5,22e-6, standart sapmada 1,16e-5 idi. Kodun eğitim kapsamı ayrıca incelendi, tolerans 2e-5 olarak açıkça kaydedildi; tüm verinin ortalamasıyla en büyük fark 0,0223 idi. Mevcut doğrulama/test tahmin etiketlerinin tamamı önceki CSV'lerle eşleşti. Bu tolerans nedeniyle bit düzeyinde yeniden üretim iddiası yok.", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(output / "README.md"), "figure": str(output / "audit_overview.png")}, indent=2))


if __name__ == "__main__":
    main()
