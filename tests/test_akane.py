"""Public tests require only NumPy. No checkpoints, external APIs or catalog files."""

import io
import json
import math
import unittest
from itertools import permutations

from akane_server import create_wsgi_app, exact_constrained_dp
from akane_server.demo import example


class RankingTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(example(1), [1, 2, 3, 4])
        self.assertEqual(example(2), [1, 2, 4, 5])
        self.assertEqual(example(3), [1, 4, 5, 6])

    def test_tiny_pools(self):
        self.assertEqual(exact_constrained_dp([], [], [], k=5), [])
        self.assertEqual(exact_constrained_dp([(1, 1)], [], [], k=1, max_direct=0), [])
        self.assertEqual(exact_constrained_dp([(1, 1)], [], [(0.5, 2)], k=4, min_novel=3), [1, 2])

    def test_optimum_against_exhaustive_search(self):
        for scores in [(0.4, 0.13, 0.19, 0.17, 0.11), (0.2,) * 5]:
            d, o, n = [[(scores[i], i) for i in ids] for ids in ((0, 1), (2,), (3, 4))]

            def gain(order):
                return sum(scores[i] / math.log2(pos + 2) for pos, i in enumerate(order))

            for k in range(1, 6):
                for cap in range(3):
                    count = min(k, cap + len(o) + len(n))
                    for floor in range(k + 1):
                        out = exact_constrained_dp(d, o, n, k=k, min_novel=floor, max_direct=cap)
                        valid = [order for order in permutations(range(5), count)
                                 if sum(i < 2 for i in order) <= cap
                                 and sum(i > 2 for i in order) >= min(count, floor, 2)]
                        self.assertIn(tuple(out), valid)
                        self.assertAlmostEqual(gain(out), max(map(gain, valid)))


class RequestTest(unittest.TestCase):
    def post(self, payload):
        class Echo:
            def recommend(self, history, **options):
                return {"history": history, **options}

        raw = json.dumps(payload).encode("utf-8")
        env = {"REQUEST_METHOD": "POST", "PATH_INFO": "/api/recommend",
               "CONTENT_LENGTH": str(len(raw)), "wsgi.input": io.BytesIO(raw)}
        statuses = []
        response = create_wsgi_app(Echo())(env, lambda code, headers: statuses.append(code))
        return int(statuses[0].split()[0]), json.loads(b"".join(response))

    def test_extension_request(self):
        req = {"history": ["A", 2], "media_types": ["manga", "oneshot"],
               "top_k": 44, "dp_min_novel": 16, "dp_max_direct": 16, "dedup_franchise": False}
        code, echoed = self.post(req)
        self.assertEqual(code, 200)
        for key, value in req.items():
            self.assertEqual(echoed[key], value)

    def test_invalid_size(self):
        code, _ = self.post({"top_k": True})
        self.assertEqual(code, 400)


if __name__ == "__main__":
    unittest.main()
