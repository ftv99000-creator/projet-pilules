import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.candidate_detection import split_merged
from src.counter import process_array


class EdgeDetectionTests(unittest.TestCase):
    def test_default_uses_separation(self):
        image = np.full((100, 100, 3), 235, dtype=np.uint8)
        with patch("src.counter.candidate_detection.detect", return_value=([], {})) as detect:
            _, counts, _, _ = process_array(image)
        detect.assert_called_once()
        self.assertEqual(counts["total"], 0)

    def test_removed_detection_methods_are_rejected(self):
        image = np.full((100, 100, 3), 235, dtype=np.uint8)
        for method in ("global", "otsu", "adaptatif", "saturation"):
            with self.subTest(method=method), self.assertRaises(ValueError):
                process_array(image, method=method)

    def test_blank_image(self):
        image = np.full((300, 400, 3), 235, dtype=np.uint8)
        objects, counts, _, steps = process_array(image, method="multiseuil")
        self.assertEqual(counts["total"], 0)
        self.assertTrue(objects.empty)
        self.assertIn("masque_multiseuil", steps)

    def test_two_separate_objects(self):
        image = np.full((300, 400, 3), 235, dtype=np.uint8)
        cv2.ellipse(image, (100, 150), (35, 22), 20, 0, 360, (50, 60, 90), -1)
        cv2.ellipse(image, (290, 150), (35, 22), -20, 0, 360, (80, 70, 40), -1)
        objects, counts, annotated, _ = process_array(image, method="multiseuil")
        self.assertEqual(counts["total"], 2)
        self.assertEqual(len(objects), 2)
        self.assertEqual(annotated.shape, image.shape)

    def test_minimum_area_is_applied(self):
        image = np.full((300, 400, 3), 235, dtype=np.uint8)
        cv2.circle(image, (200, 150), 25, (30, 30, 30), -1)
        _, counts, _, _ = process_array(image, method="multiseuil", min_area=20000)
        self.assertEqual(counts["total"], 0)

    def test_separation_of_two_contours(self):
        mask = np.zeros((200, 300), np.uint8)
        cv2.circle(mask, (120, 100), 30, 255, -1)
        cv2.circle(mask, (176, 100), 30, 255, -1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        merged = cv2.convexHull(contours[0])
        pieces = []
        for x in (120, 176):
            circle = np.zeros_like(mask)
            cv2.circle(circle, (x, 100), 28, 255, -1)
            c, _ = cv2.findContours(circle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pieces.append(cv2.convexHull(c[0]))
        self.assertEqual(len(split_merged([merged], pieces, [0.9, 0.9], 0.65)), 2)

    def test_separation_on_blank_image(self):
        image = np.full((300, 400, 3), 235, dtype=np.uint8)
        _, counts, _, steps = process_array(image, method="separation")
        self.assertEqual(counts["total"], 0)
        self.assertIn("masque_separation", steps)


if __name__ == "__main__":
    unittest.main()
