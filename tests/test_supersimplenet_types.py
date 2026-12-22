"""Multiclass adaptation, mask alignment, and RGB-only preprocessing checks."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F

from supersimplenet_types import SuperSimpleNetTypes, prepare_cap, supervised_loss
from defect_types import classifier_path, load_type_classifier


class FakeExtractor(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.feature_dim = (8, 8, 8)
        self.conv = nn.Conv2d(3, 8, 1)

    def forward(self, images):
        with torch.no_grad():
            return F.adaptive_avg_pool2d(self.conv(images), (8, 8))


class SuperSimpleNetTypesTests(unittest.TestCase):
    def test_multiclass_gradient_with_frozen_backbone(self):
        with patch("model.supersimplenet.FeatureExtractor", FakeExtractor):
            model = SuperSimpleNetTypes({"epochs": 2, "image_size": 32}, ["AK", "HS", "ZW"])
        model.train()
        masks = torch.zeros(2, 1, 8, 8); masks[:, :, 3:5, 3:5] = 1
        maps, logits = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (2, 3))
        loss, _, _ = supervised_loss(maps, logits, masks, torch.tensor([0, 2]), torch.ones(3))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.feature_adaptor.projection.weight.grad)
        self.assertIsNotNone(model.discriminator.fc_score.weight.grad)
        self.assertIsNone(model.feature_extractor.conv.weight.grad)
        self.assertFalse(model.config["noise"])

    def test_mask_does_not_change_rgb_geometry_or_pixels(self):
        image = Image.new("RGB", (128, 96), (1, 1, 1))
        ImageDraw.Draw(image).ellipse((24, 12, 104, 88), fill=(180, 180, 180))
        mask = Image.new("L", image.size); ImageDraw.Draw(mask).rectangle((60, 40, 62, 42), fill=255)
        with_mask, cropped_mask = prepare_cap(image, mask)
        without_mask, _ = prepare_cap(image)
        np.testing.assert_array_equal(np.asarray(with_mask), np.asarray(without_mask))
        self.assertEqual(with_mask.width, with_mask.height)
        self.assertEqual(int((np.asarray(cropped_mask) > 0).sum()), 9)
        self.assertEqual(tuple(np.asarray(with_mask)[0, 0]), (0, 0, 0))

    def test_rgb_crop_cannot_silently_drop_labelled_defects(self):
        image = Image.new("RGB", (128, 128))
        ImageDraw.Draw(image).ellipse((32, 32, 96, 96), fill="white")
        mask = Image.new("L", image.size); ImageDraw.Draw(mask).rectangle((0, 0, 3, 3), fill=255)
        with self.assertRaisesRegex(ValueError, "excludes labelled"):
            prepare_cap(image, mask)

    def test_backend_dispatch_and_paths(self):
        config = {"defect_type_backend": "supersimplenet", "supersimplenet_type_model": "outputs/new/model.pt"}
        self.assertTrue(str(classifier_path(config)).replace("\\", "/").endswith("outputs/new/model.pt"))
        with patch("supersimplenet_types.SuperSimpleNetTypeClassifier") as factory:
            self.assertIs(load_type_classifier(classifier_path(config), config), factory.return_value)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            load_type_classifier(classifier_path({}), {"defect_type_backend": "invalid"})


if __name__ == "__main__":
    unittest.main()
