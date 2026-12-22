"""Check saved evidence and reload a measured checkpoint for one real image."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / "model-cache"))
import prototype as p

RUN = ROOT / "outputs/experiments/epochs_5_10_30_fixed_lr_20261025"
manifest = json.loads((RUN / "experiment.json").read_text())
preserved = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
             for path, digest in manifest["source_sha256"].items()}
assert all(preserved.values()), preserved
complete = json.loads((RUN / "complete.json").read_text())
assert complete["status"] == "completed"
checks = []
for r in complete["comparisons"]:
    directory = RUN / "checkpoints" / f'epoch_{r["epoch"]:03}'
    rows = list(csv.DictReader((directory / "test_results.csv").open(encoding="utf-8")))
    val = list(csv.DictReader((directory / "validation.csv").open(encoding="utf-8")))
    y = np.array([int(v["true_label"]) for v in rows])
    s = np.array([float(v["score"]) for v in rows])
    assert len(rows) == 362 and len(val) == 39
    threshold = float(np.quantile([float(v["score"]) for v in val], .99))
    assert threshold == r["threshold"]
    assert abs(roc_auc_score(y, s) - r["image_auroc"]) < 1e-12
    assert abs(f1_score(y, s >= threshold) - r["f1"]) < 1e-12
    assert abs(recall_score(y, s >= threshold) - r["recall"]) < 1e-12
    checks.append({"epoch": r["epoch"], "test_rows": len(rows),
                   "validation_rows": len(val), "metrics_recomputed": True})
config = p.load_config(ROOT / "config.json")
config["checkpoint"] = str(RUN / "checkpoints/epoch_030/weights.pt")
model = p.new_model(config, checkpoint=True)
model.eval()
with Image.open(rows[0]["image_path"]) as image:
    actual, _, _, _ = p.infer(model, image, config)
expected = float(rows[0]["score"])
assert abs(actual - expected) < 1e-7, (actual, expected)
archive_hash = hashlib.sha256((ROOT / "sohbet-kaydi.md").read_bytes()).hexdigest()
assert archive_hash == "d43e9d66337b4377697348af5d79bea9899a94226287e57fd41bb5ccfa22114a"
result = {"preserved_sources": preserved, "selected_checkpoints": checks,
          "reload_epoch_30_score": actual, "recorded_score": expected,
          "archive_unchanged": True}
(RUN / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
