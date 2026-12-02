import unittest

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
)


class RetrievalMetricTests(unittest.TestCase):
    def test_precision_at_k(self):
        self.assertAlmostEqual(precision_at_k(["a", "b", "c"], {"a", "c"}, 2), 0.5)

    def test_recall_at_k(self):
        self.assertAlmostEqual(recall_at_k(["a", "b", "c"], {"a", "c"}, 2), 0.5)

    def test_reciprocal_rank(self):
        self.assertAlmostEqual(reciprocal_rank(["x", "b", "a"], {"a", "b"}), 0.5)

    def test_mrr(self):
        runs = [(["a", "b"], {"a"}), (["x", "b"], {"b"})]
        self.assertAlmostEqual(mean_reciprocal_rank(runs), 0.75)


if __name__ == "__main__":
    unittest.main()
