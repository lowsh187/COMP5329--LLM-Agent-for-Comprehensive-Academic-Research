import unittest
from app.retrieval_metrics import evaluate


class RetrievalMetricsTest(unittest.TestCase):
    def test_incomplete_and_unjudged_results_are_not_hidden(self):
        result = evaluate(["a", "b"], {"a": 3, "b": 0, "c": 2}, 5)
        self.assertEqual(result["precision@5"], .2)
        self.assertEqual(result["recall@5"], .5)
        self.assertEqual(result["fill_rate@5"], .4)
        self.assertGreater(result["ndcg@5"], 0)
        with self.assertRaises(ValueError):
            evaluate(["unknown"], {"a": 3})
