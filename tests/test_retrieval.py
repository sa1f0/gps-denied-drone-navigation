import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import faiss
import numpy as np

from localnav import retrieval
from localnav.retrieval import Retriever, balance, balanced


def unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        places, shared = rng.normal(size=(1500, 512)), rng.normal(size=(6, 512))
        # All photos of one map share a few strong traits, which say nothing about the place.
        mood = lambda: rng.normal(1, 1, (1500, 6)) @ shared
        self.map, self.photos = unit(places + 3 * mood()), unit(places + 3 * mood())

    def first(self, photos, pieces):
        return ((photos @ pieces.T).argmax(1) == np.arange(len(photos))).mean()

    def test_balancing_ignores_what_all_pieces_of_a_map_share(self):
        fitted = balance(self.map, .5)
        self.assertGreater(self.first(balanced(self.photos, *fitted), balanced(self.map, *fitted)), self.first(self.photos, self.map) + .2)

    def test_search_uses_the_saved_balance(self):
        with tempfile.TemporaryDirectory() as folder:
            folder, fitted = Path(folder), balance(self.map)
            (folder / "net.onnx").write_bytes(b"x")
            for on in (True, False):
                index = faiss.IndexFlatIP(512)
                index.add(balanced(self.map, *fitted) if on else self.map)
                faiss.write_index(index, str(folder / "satellite.faiss"))
                np.savez(folder / "balance.npz", centre=fitted[0], matrix=fitted[1])
                (folder / "metadata.json").write_text(json.dumps(dict(tiles=list(range(1500)), drone_sha256=retrieval.digest(folder / "net.onnx"), balanced=on)))
                with mock.patch.object(retrieval, "Encoder", lambda path: lambda photo: self.map[7:8]):
                    place, score = Retriever(folder, folder / "net.onnx").search(None, 1)[0]
                self.assertEqual(place, 7)
                self.assertAlmostEqual(score, 1, 4)


if __name__ == "__main__":
    unittest.main()
