"""Check optional type inference against the unchanged anomaly model and UI.

Run from project root: .venv_gpu/Scripts/python.exe experiments/verify_defect_types.py
Writes only to a new directory under outputs/defect_type_verification/.
"""

import gc
import io
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
# Keep third-party test scratch files in the project's writable workspace.
tempfile.tempdir = str(PROJECT / ".tmp")

import numpy as np
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from defect_types import load_type_classifier, classifier_path, predict_defect_type, sha256
from prototype import infer, load_config, load_samples, new_model


def main():
    config = load_config(PROJECT / "config.json")
    path = classifier_path(config)
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    preserved = manifest["preserved_anomaly_artifacts_sha256"]
    assert all(sha256(Path(name)) == digest for name, digest in preserved.items())
    output = PROJECT / "outputs" / "defect_type_verification" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    samples = load_samples(config)
    normal = next(s.image for s in samples["test"] if s.label == 0)
    split = json.loads((path.parent / "split.json").read_text(encoding="utf-8"))
    defective = Path(split["test"][0]["image"])
    checkpoint = Path(config["app_checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = PROJECT / checkpoint
    threshold = json.loads((checkpoint.parent / "training.json").read_text(encoding="utf-8"))["threshold"]
    anomaly_config = dict(config, checkpoint=str(checkpoint))
    model = new_model(anomaly_config, checkpoint=True).eval()
    classifier = load_type_classifier(path, config)
    checks = []
    for image_path in (normal, defective):
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        before_score, before_heat, _, _ = infer(model, image, config)
        prediction = "anomalous" if before_score >= threshold else "normal"
        result = predict_defect_type(image, prediction, config, classifier)
        after_score, after_heat, _, _ = infer(model, image, config)
        np.testing.assert_allclose(after_score, before_score, atol=1e-7, rtol=0)
        np.testing.assert_allclose(after_heat, before_heat, atol=1e-7, rtol=0)
        assert result["status"] == ("predicted" if prediction == "anomalous" else "normal"), result
        checks.append({"image": str(image_path), "prediction": prediction,
                       "anomaly_score": before_score, "score_and_heatmap_unchanged": True,
                       "defect_type": result})
    assert checks[0]["prediction"] == "normal" and checks[1]["prediction"] == "anomalous"
    del model, classifier
    gc.collect()
    torch.cuda.empty_cache()
    ui_checks = []
    for name, image_path in (("normal", normal), ("defective", defective),
                             ("missing_type_model", defective), ("broken_type_model", defective)):
        ui_config = dict(config, output_dir=str(output / name))
        type_key = "supersimplenet_type_model" if config.get("defect_type_backend") == "supersimplenet" else "defect_type_model"
        if name == "missing_type_model":
            ui_config[type_key] = str(output / "missing.npz")
        elif name == "broken_type_model":
            broken = output / "broken.npz"
            broken.write_bytes(b"invalid optional artifact")
            broken.with_suffix(".json").write_text("{}", encoding="utf-8")
            ui_config[type_key] = str(broken)
        with patch("prototype.load_config", return_value=ui_config), \
                patch("streamlit.file_uploader", return_value=io.BytesIO(image_path.read_bytes())), \
                patch("streamlit.button", return_value=True):
            app = AppTest.from_file(str(PROJECT / "app.py")).run(timeout=120)
        assert not app.exception, [entry.message for entry in app.exception]
        displayed = [entry.value for entry in app.markdown]
        assert any("Tahmin:" in text for text in displayed), displayed
        assert any("Model çıkarımı:" in text for text in displayed), displayed
        if name == "defective":
            assert any("Tahmini kusur türü:" in text for text in displayed), displayed
        else:
            assert not any("Tahmini kusur türü:" in text for text in displayed), displayed
        if name == "missing_type_model":
            assert len(app.info) == 1
        if name == "broken_type_model":
            assert len(app.warning) == 1
        ui_checks.append({"case": name, "passed": True})
        print(f"UI {name}: passed", flush=True)
    assert all(sha256(Path(name)) == digest for name, digest in preserved.items())
    result = {"preserved_anomaly_artifacts": True, "inference_checks": checks, "ui_checks": ui_checks}
    (output / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "checks": result}, indent=2))


if __name__ == "__main__":
    main()
