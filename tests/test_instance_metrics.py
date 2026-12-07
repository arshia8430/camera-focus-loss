import unittest

import numpy as np

from instance_metrics import instance_overlap


class InstanceOverlapTests(unittest.TestCase):
    def score(self, left, right):
        return instance_overlap(np.array(left), np.array(right))

    def test_self_and_permuted_ids(self):
        labels = [[1, 1, 2, 0]]
        self.assertEqual(self.score(labels, labels)["instance_miou"], 1)
        self.assertEqual(self.score(labels, [[2, 2, 1, 0]])["instance_miou"], 0)

    def test_partial_and_missing_instance(self):
        a, b = [[1, 1, 1, 0, 2]], [[1, 1, 0, 1, 0]]
        score = self.score(a, b)
        self.assertAlmostEqual(score["instance_miou"], 0.25)
        self.assertAlmostEqual(score["instance_dice"], 1 / 3)
        self.assertAlmostEqual(score["instance_micro_iou"], 0.4)
        self.assertEqual(score, self.score(b, a))
        self.assertEqual(score["instances_in_union"], 2)

    def test_disjoint_and_new_visibility(self):
        self.assertEqual(self.score([[1, 0]], [[0, 1]])["instance_miou"], 0)
        self.assertEqual(self.score([[0, 0]], [[0, 7]])["instance_miou"], 0)

    def test_empty_and_void(self):
        self.assertTrue(np.isnan(self.score([[0, 0]], [[0, 0]])["instance_miou"]))
        self.assertTrue(np.isnan(self.score([[-1]], [[7]])["instance_miou"]))
        score = self.score([[4, -1, 5]], [[4, 8, -1]])
        self.assertEqual(score["instance_miou"], 1)
        self.assertEqual(score["valid_pixels"], 1)

    def test_sparse_ids_and_input_validation(self):
        labels = [[0, 2**40]]
        self.assertEqual(self.score(labels, labels)["instance_miou"], 1)
        with self.assertRaises(ValueError):
            self.score([[1]], [[1, 2]])
        with self.assertRaises(ValueError):
            self.score([[-2]], [[1]])
        with self.assertRaises(TypeError):
            self.score([[1.0]], [[1]])


if __name__ == "__main__":
    unittest.main()
