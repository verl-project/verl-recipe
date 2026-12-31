import tempfile
import unittest
from pathlib import Path

from generate_cache.generation_reuse import Response, accepted_length, cache_path, load_response, save_response


class CacheTest(unittest.TestCase):
    def test_keys(self):
        key = cache_path("root", "m", [1, 2], 0)
        self.assertEqual(key, cache_path("root", "m", [1, 2], 0))
        self.assertNotEqual(key, cache_path("root", "m", [1, 2], 1))
        self.assertNotEqual(key, cache_path("root", "m", [2, 1], 0))
        self.assertNotEqual(key, cache_path("root", "n", [1, 2], 0))

    def test_roundtrip_and_replacement(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sub" / "file"
            self.assertIsNone(load_response(path))
            for step in (1, 2):
                item = Response([1, 2], [-1.0, -2.0], step)
                save_response(path, item)
                self.assertEqual(load_response(path), item)
            self.assertEqual(list(path.parent.iterdir()), [path])
            path.write_text("bad", encoding="utf-8")
            self.assertIsNone(load_response(path))

    def test_invalid_response(self):
        for values in ([], [float("nan")], [1.0]):
            with self.assertRaises(ValueError):
                Response([1], values, 1)

    def test_first_rejection(self):
        self.assertEqual(accepted_length([-1] * 3, [-1, -3, -1], 0, draw=lambda: 0.5), 1)
        self.assertEqual(accepted_length([-1] * 3, [-1, -3, -1], 2), 3)
        self.assertEqual(accepted_length([-1] * 3, [-1], 0), 1)

    def test_absolute_threshold(self):
        self.assertEqual(accepted_length([-5], [-5], 1, 0.1), 0)
        with self.assertRaises(ValueError):
            accepted_length([-5], [-5], 1, 0)
