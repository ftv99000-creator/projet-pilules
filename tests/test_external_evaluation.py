import unittest

import numpy as np

from tools.evaluate_mediseg import iou_matrix, match_boxes


class ExternalEvaluationTests(unittest.TestCase):
    def test_iou_identical_and_disjoint(self):
        values = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [20, 20, 5, 5]])
        np.testing.assert_allclose(values, [[1, 0]])

    def test_matching_prioritizes_valid_pairs(self):
        pairs = match_boxes(np.array([[0.9, 0.51], [0.51, 0.49]]))
        self.assertEqual(set(pairs), {(0, 1), (1, 0)})

    def test_no_predictions(self):
        self.assertEqual(match_boxes(iou_matrix([], [[0, 0, 10, 10]])), [])


if __name__ == '__main__':
    unittest.main()
