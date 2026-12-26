"""Behavioral scenarios for optional defect-type abstention."""

from PIL import Image
import unittest
from inspection import InspectionService, InspectionBatch
from unittest.mock import Mock, patch

import app
from defect_types import apply_type_threshold, predict_defect_type


class UnknownTypeScenarios(unittest.TestCase):
    def setUp(self):
        self.raw = {"status": "predicted", "predicted_type": "HS",
                    "class_scores": {"AK": 0.2, "HS": 0.8},
                    "unsupported_types": ["QS"]}

    def test_disabled_threshold_leaves_existing_prediction_unchanged(self):
        for config in ({}, {"defect_type_min_scores": {}},
                       {"defect_type_min_scores": {"linear": 0.9}}):
            with self.subTest(config=config):
                self.assertEqual(apply_type_threshold(self.raw, config, "supersimplenet"), self.raw)
                self.assertNotIn("candidate_type", self.raw)

    def test_each_backend_uses_its_own_threshold(self):
        config = {"defect_type_min_scores": {"linear": 0.9, "supersimplenet": 0.7}}
        self.assertEqual(apply_type_threshold(self.raw, config, "linear")["predicted_type"], "unknown")
        self.assertEqual(apply_type_threshold(self.raw, config, "supersimplenet")["predicted_type"], "HS")

    def test_invalid_configuration_does_not_discard_anomaly_result(self):
        classifier = Mock()
        classifier.predict.side_effect = lambda image, config: apply_type_threshold(self.raw, config, "linear")
        result = predict_defect_type(None, "anomalous", {"defect_type_min_scores": {"linear": -0.1}}, classifier)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["predicted_type"])
        self.assertIn("ValueError", result["error"])

    def enrich(self, status, classifier):
        service = InspectionService()
        self.addCleanup(service.decisions.shutdown)
        self.addCleanup(service.details.shutdown)
        batch = InspectionBatch()
        batch.records.append(dict(id=1, status=status, score=0.7, threshold=0.5, model_ms=5))
        image = Image.new("RGB", (32, 32))
        with patch("prototype.render_visuals", return_value=(image, image)), \
             patch("defect_types.load_type_classifier", return_value=classifier) as load, \
             patch("defect_types.classifier_path") as path:
            service.enrich(batch, 1, image, None, status)
            if status == "ok":
                path.assert_not_called()
                load.assert_not_called()
        return batch.snapshot()[0][0]

    def test_unknown_and_accepted_predictions_are_shown_with_scores(self):
        for threshold, label in ((0.9, "Unknown type"), (0.8, "Scratch (HS)")):
            with self.subTest(threshold=threshold):
                classifier = Mock()
                classifier.predict.return_value = apply_type_threshold(
                    self.raw, {"defect_type_min_scores": {"linear": threshold}}, "linear")
                row = self.enrich("defect", classifier)
                with patch.object(app, "st") as ui:
                    app.dashboard(None, [row], {})
                    self.assertIn(f"<strong>{label}</strong>", ui.html.call_args.args[0])
                    self.assertTrue(any(f"Defect type threshold {threshold:.4f}" in call.args[0]
                                        for call in ui.caption.call_args_list))
                    self.assertEqual(ui.table.call_args.args[0][0],
                                     {"Defect type": "Scratch (HS)", "Classifier score": 0.8})

    def test_normal_images_do_not_load_type_model(self):
        classifier = Mock()
        row = self.enrich("ok", classifier)
        classifier.predict.assert_not_called()
        self.assertNotIn("defect_type", row)


if __name__ == "__main__":
    unittest.main()
