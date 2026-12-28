import unittest

import numpy as np
import pandas as pd

from src import review


class ReviewTests(unittest.TestCase):
    def test_corrected_counts_and_image(self):
        table = pd.DataFrame([
            dict(label="ronde", x=10, y=15, width=30, height=30),
            dict(label="capsule", x=70, y=20, width=45, height=20),
        ])
        corrected, invalid = review.validate(table, 150, 100)
        self.assertEqual(invalid, [])
        self.assertEqual(review.counts(corrected)["total"], 2)
        image = np.zeros((100, 150, 3), np.uint8)
        self.assertEqual(review.draw(image, corrected, grid=True).shape, image.shape)

    def test_rejects_boxes_outside_image_and_missing_labels(self):
        table = pd.DataFrame([
            dict(label="ovale", x=90, y=10, width=20, height=20),
            dict(label=None, x=1, y=1, width=2, height=2),
        ])
        corrected, invalid = review.validate(table, 100, 100)
        self.assertIsNone(corrected)
        self.assertEqual(invalid, [1, 2])

    def test_empty_review(self):
        table = review.initial_table(pd.DataFrame())
        corrected, invalid = review.validate(table, 100, 100)
        self.assertEqual(invalid, [])
        self.assertEqual(review.counts(corrected)["total"], 0)
