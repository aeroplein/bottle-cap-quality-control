"""Run a disposable normal-only SuperSimpleNet experiment."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prototype import PROJECT, Sample, infer, load_config, new_model, train_model


def images_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise ValueError(f"Klasör bulunamadı: {folder}")
    images = sorted(p.resolve() for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"JPG veya PNG bulunamadı: {folder}")
    return images


def score_test(model, config, path: Path, expected: str, threshold: float) -> bool:
    with Image.open(path) as image:
        score, heatmap, _, _ = infer(model, image, config)
    decision = "kusurlu" if score >= threshold else "normal"
    saturated = 100 * float((heatmap >= 0.99).mean())
    print(f"{path.name}: beklenen={expected}, tahmin={decision}, skor={score:.6f}, "
          f"haritada 0,99 ve üzeri=%{saturated:.2f}", flush=True)
    return decision == expected


def main():
    parser = argparse.ArgumentParser(
        description="Geçici kapak deneyi. Sağlam havuzunda her fiziksel kapağa bir fotoğraf koy."
    )
    parser.add_argument("saglam_havuzu", type=Path)
    parser.add_argument("--test-saglam", type=Path)
    parser.add_argument("--test-kusurlu", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs en az 1 olmalı.")
    try:
        normal = images_in(args.saglam_havuzu)
        if len(normal) < 10:
            raise ValueError("En az 10 farklı sağlam kapağın fotoğrafı gerekiyor.")
        tests = {
            "normal": images_in(args.test_saglam) if args.test_saglam else [],
            "kusurlu": images_in(args.test_kusurlu) if args.test_kusurlu else [],
        }
        files = normal + tests["normal"] + tests["kusurlu"]
        if len(files) != len(set(files)):
            raise ValueError("Aynı görüntü dosyası birden çok bölümde kullanılmış.")
    except ValueError as exc:
        parser.error(str(exc))

    # Each image in this folder represents a different physical cap.
    samples = {"train": [Sample(path, None, 0, "OK", path.name, "C1", "train")
                         for path in normal]}
    config = load_config(PROJECT / "config.json")
    config.update(epochs=args.epochs, validation_fraction=0.2)
    torch.hub.set_dir(str(PROJECT / "model-cache" / "hub"))
    count_val = round(len(normal) * config["validation_fraction"])
    print(f"{len(normal)-count_val} sağlam eğitim, {count_val} sağlam eşik doğrulama. "
          "Her fotoğraf farklı bir fiziksel kapağa ait olmalı.", flush=True)

    with TemporaryDirectory(prefix="kapak-egitim-") as temporary:
        output = Path(temporary)
        config.update(output_dir=str(output), checkpoint=str(output / "weights.pt"))
        print(f"Geçici çalışma klasörü: {output}", flush=True)
        train_model(config, samples, smoke=False)
        threshold = json.loads((output / "training.json").read_text(encoding="utf-8"))["threshold"]
        print(f"Deneme karar eşiği: {threshold:.6f}", flush=True)
        if any(tests.values()):
            model = new_model(config, checkpoint=True).eval()
            for expected, paths in tests.items():
                if paths:
                    correct = sum(score_test(model, config, p, expected, threshold) for p in paths)
                    print(f"{expected}: {correct}/{len(paths)} doğru", flush=True)
        else:
            print("Ayrı test görüntüsü verilmedi. Yalnızca eğitim ve eşik seçimi yapıldı.")
    print("Geçici ağırlık ve eğitim çıktıları temizlendi.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Deneme durduruldu.")
