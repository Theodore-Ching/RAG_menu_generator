import unittest

from retrieval import _rrf_fuse


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_combines_rankings_from_multiple_retrievers(self):
        rankings = [
            [1, 2, 3],
            [2, 1, 4],
            [2, 4, 1],
        ]

        scores = _rrf_fuse(rankings, rrf_constant=60)

        self.assertGreater(scores[2], scores[1])
        self.assertEqual(set(scores), {1, 2, 3, 4})

    def test_empty_rankings_return_no_candidates(self):
        self.assertEqual(_rrf_fuse([[], []], rrf_constant=60), {})


if __name__ == "__main__":
    unittest.main()
