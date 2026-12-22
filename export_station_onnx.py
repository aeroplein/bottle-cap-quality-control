"""Export frozen ramp models and replay the existing held-out pilot images."""
import csv
import json

import onnx
import onnxruntime as ort
import torch
from PIL import Image

from station_model import CUT, PACK, PROJECT, SSN, SURFACE, Pilot, digest


class ResNetClassifier(torch.nn.Module):
    def __init__(self, pilot):
        super().__init__()
        self.backbone = pilot.net
        for name, values in pilot.params.items():
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.float64))

    def forward(self, images):
        features = self.backbone(images).to(torch.float64)
        logit = ((features - self.mean) / self.scale) @ self.coef + self.bias
        return torch.sigmoid(logit)


class SurfaceModel(torch.nn.Module):
    def __init__(self, pilot):
        super().__init__()
        self.model = pilot.ssn

    def forward(self, images):
        return self.model(images)[0]


class FixedGaussianBlur(torch.nn.Module):
    def __init__(self, blur):
        super().__init__()
        size = blur.kernel_size[0]
        self.radius = size // 2
        # Recover the existing blur kernel away from the reflection boundary.
        impulse = torch.zeros(1, 1, 2 * size + 1, 2 * size + 1)
        impulse[:, :, size, size] = 1
        window = slice(size - self.radius, size + self.radius + 1)
        self.register_buffer("kernel", blur(impulse)[:, :, window, window].contiguous())

    def forward(self, heatmap):
        padded = torch.nn.functional.pad(heatmap, (self.radius,) * 4, mode="reflect")
        return torch.nn.functional.conv2d(padded, self.kernel)


def export_model(model, size, output_name, path):
    model.cpu().eval()
    torch.onnx.export(
        model, (torch.zeros(1, 3, size, size),), str(path),
        input_names=["image"], output_names=[output_name], opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path), full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class OnnxPilot(Pilot):
    def __init__(self, name, transform, resnet, surface):
        self.name = name
        self.tr = transform
        self.resnet = resnet
        self.surface = surface

    def resnet_score(self, crop):
        return float(self.resnet.run(None, {"image": self.tr(crop)[None].numpy()})[0][0])

    def surface_heatmap(self, image):
        full = self.tr(image.resize((256, 256), Image.Resampling.BILINEAR))
        return self.surface.run(None, {"image": full[None].numpy()})[0][0, 0]


def main():
    torch.set_num_threads(2)
    output = PROJECT / "outputs/station_onnx"
    output.mkdir(exist_ok=True)
    pilot = Pilot("Combined OR")
    resnet_path = output / "resnet18_classifier.onnx"
    surface_path = output / "supersimplenet_surface.onnx"
    resnet = export_model(ResNetClassifier(pilot), 224, "defect_probability", resnet_path)
    generator = pilot.ssn.anomaly_map_generator
    original_blur = generator.blur
    generator.blur = FixedGaussianBlur(original_blur)
    try:
        surface = export_model(SurfaceModel(pilot), 256, "heatmap", surface_path)
    finally:
        generator.blur = original_blur
    pilot.device = "cpu"
    exported = OnnxPilot(pilot.name, pilot.tr, resnet, surface)

    manifest = PROJECT / "outputs/Rapor_4_Goruntu_ID_Etiketleri.json"
    cases = [
        row for row in json.loads(manifest.read_text(encoding="utf-8"))["kayitlar"]
        if row["deney_grubu"] == "rampa_pilotu_test"
    ]
    if len(cases) != 60 or len({row["goruntu_id"] for row in cases}) != 60:
        raise ValueError("Expected 60 distinct held-out ramp images")

    rows = []
    for case in cases:
        with Image.open(PROJECT / case["dosya_yolu"]) as source:
            image = source.convert("RGB")
        before = pilot.predict(image)
        after = exported.predict(image)
        rows.append({
            "image_id": case["goruntu_id"],
            "pytorch_resnet_score": before["score"],
            "onnx_resnet_score": after["score"],
            "resnet_match": (before["score"] >= 0.5) == (after["score"] >= 0.5),
            "pytorch_surface_score": before["surface"],
            "onnx_surface_score": after["surface"],
            "pytorch_combined_decision": before["decision"],
            "onnx_combined_decision": after["decision"],
            "combined_match": before["decision"] == after["decision"],
        })

    with (output / "decision_comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "samples": len(rows),
        "runtime": "CPU",
        "opset": 17,
        "training": False,
        "station_version": pilot.version,
        "checkpoint_digest_prefixes": {"classifier": digest(PACK), "surface": digest(SSN)},
        "onnx_digest_prefixes": {"classifier": digest(resnet_path), "surface": digest(surface_path)},
        "thresholds": {"resnet": 0.5, "combined_resnet": CUT, "combined_surface": SURFACE},
        "resnet_matches": sum(row["resnet_match"] for row in rows),
        "combined_matches": sum(row["combined_match"] for row in rows),
        "max_resnet_score_delta": max(abs(row["pytorch_resnet_score"] - row["onnx_resnet_score"]) for row in rows),
        "max_surface_score_delta": max(abs(row["pytorch_surface_score"] - row["onnx_surface_score"]) for row in rows),
    }
    (output / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["resnet_matches"] != len(rows) or summary["combined_matches"] != len(rows):
        raise SystemExit("ONNX decision parity failed")


if __name__ == "__main__":
    main()
