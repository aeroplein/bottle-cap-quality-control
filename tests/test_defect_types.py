"""Checks for leakage, persisted classifier parity, and optional-stage isolation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from defect_types import apply_type_threshold, linear_probabilities, predict_defect_type, split_defects, train
from prototype import Sample

TEST_TEMP = Path(__file__).resolve().parents[1] / ".tmp"
TEST_TEMP.mkdir(exist_ok=True)

def sample(kind, object_no, view="C1"):
    group = f"NG/{kind}/{object_no}"
    return Sample(Path(group) / f"image_{view}.jpg", None, int(kind != "OK"), kind, group, view, "test")


class DefectTypesTests(unittest.TestCase):
    def test_physical_objects_and_views_cannot_cross_partitions(self):
        samples = [sample(kind, number, view) for kind in ("AK", "HS")
                   for number in range(10) for view in ("C1", "C2")]
        samples += [sample("QS", 0), sample("OK", 0)]
        parts, unsupported = split_defects(samples, 42)
        self.assertIn("QS", unsupported)
        groups = {key: {s.object_id for s in rows} for key, rows in parts.items()}
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertEqual(sum(map(len, parts.values())), 40)
        self.assertEqual(parts, split_defects(samples, 42)[0])
        for rows in parts.values():
            self.assertEqual({s.anomaly_class for s in rows}, {"AK", "HS"})

    def test_insufficient_supported_classes_are_rejected(self):
        with self.assertRaises(ValueError):
            split_defects([sample("QS", 0), sample("AK", 0)], 42)

    def test_conflicting_object_labels_are_rejected(self):
        row = sample("AK", 0)
        conflict = Sample(row.image, None, 1, "HS", row.object_id, "C1", "test")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            split_defects([row, conflict], 42)

    def test_exported_linear_model_matches_sklearn_binary_and_multiclass(self):
        rng = np.random.default_rng(42)
        for n_classes in (2, 3):
            with self.subTest(classes=n_classes):
                features = rng.normal(size=(60, 8))
                labels = np.arange(60) % n_classes
                scaler = StandardScaler().fit(features[:40])
                classifier = LogisticRegression(C=0.1, class_weight="balanced")
                classifier.fit(scaler.transform(features[:40]), labels[:40])
                with tempfile.TemporaryDirectory(dir=TEST_TEMP) as directory:
                    path = Path(directory) / "model.npz"
                    np.savez_compressed(path, mean=scaler.mean_, scale=scaler.scale_,
                                        coef=classifier.coef_, intercept=classifier.intercept_)
                    with np.load(path, allow_pickle=False) as saved:
                        probs = linear_probabilities(features[40:], **dict(saved))
                np.testing.assert_allclose(probs, classifier.predict_proba(scaler.transform(features[40:])), atol=1e-12)

    def test_normal_or_missing_threshold_skips_classifier(self):
        classifier = Mock()
        for prediction, status in (("normal", "normal"), (None, "anomaly_threshold_missing")):
            result = predict_defect_type(None, prediction, {}, classifier)
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["predicted_type"])
        classifier.predict.assert_not_called()

    def test_type_threshold_preserves_scores_and_accepts_at_cutoff(self):
        config = {"defect_type_min_scores": {"supersimplenet": 0.8}}
        for score, expected in ((0.79, "unknown"), (0.8, "HS"), (0.81, "HS")):
            with self.subTest(score=score):
                raw = {"status": "predicted", "predicted_type": "HS",
                       "class_scores": {"AK": 1 - score, "HS": score}}
                result = apply_type_threshold(raw, config, "supersimplenet")
                self.assertEqual(result["status"], "predicted")
                self.assertEqual(result["predicted_type"], expected)
                self.assertEqual(result["rejected"], expected == "unknown")
                self.assertEqual(result["candidate_type"], "HS")
                self.assertEqual(result["candidate_score"], score)
                self.assertEqual(result["class_scores"], raw["class_scores"])
                self.assertEqual(raw["predicted_type"], "HS")
                self.assertIs(apply_type_threshold(raw, config, "linear"), raw)

    def test_invalid_type_threshold_and_nonfinite_score_are_errors(self):
        raw = {"predicted_type": "AK", "class_scores": {"AK": float("nan")}}
        for threshold in (True, "0.8", 0, 1.1, float("nan")):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                apply_type_threshold(raw, {"defect_type_min_scores": {"linear": threshold}}, "linear")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            apply_type_threshold(raw, {"defect_type_min_scores": {"linear": 0.8}}, "linear")

    def test_missing_or_failed_classifier_preserves_anomaly_flow(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as directory:
            config = {"defect_type_model": str(Path(directory) / "missing.npz")}
            self.assertEqual(predict_defect_type(None, "anomalous", config)["status"], "model_missing")
        classifier = Mock()
        classifier.predict.side_effect = RuntimeError("out of memory")
        result = predict_defect_type(None, "anomalous", {}, classifier)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["predicted_type"])

    def test_training_refuses_to_overwrite_existing_artifacts(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as directory, patch("defect_types.load_samples") as load:
            with self.assertRaises(FileExistsError):
                train({}, Path(directory))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
