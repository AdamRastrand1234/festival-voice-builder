"""Catalogue, search and Festival settings regressions without voice data."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import clunits
import multisyn
from unit_index import unit_index


class ClunitsTests(unittest.TestCase):
    def test_outside_cluster_and_beyond_64_can_win(self):
        # The CART recommends recording 0. Only recording 80 continues
        # naturally into the next phone, and that saves more than the bonus.
        n = 81
        index = np.arange(n + 1)
        ranges = np.column_stack((np.minimum(index, n - 1), index, index + 1, index * 0))
        data = {"ranges": ranges, "join": np.zeros((n + 1, 2, 4))}
        ctx = np.tile([0, 0, 1, 2, 0], (n + 1, 1))
        ctx[-1] = [0, 1, 2, 0, 0]
        db = {
            "groups": {"a": index[:n], "b": index[n:]}, "ids": np.r_[index[:n], 0],
            "occurrences": {"a": {i: i for i in range(n)}, "b": {0: 0}},
            "symbols": {"pau": 0, "a": 1, "b": 2}, "contexts": ctx,
            "distances": 1 - np.eye(3), "flags": np.zeros((n + 1, 3)),
            "features": np.zeros((n + 1, 5)), "duration_cost": np.zeros(n + 1),
            "words": np.zeros(n + 1, int), "word_cost": np.zeros(1), "vocabulary": {},
            "positions": np.zeros((n + 1, 2)), "contiguous": index == n,
            "internal": data, "boundary": data,
        }
        rows = [line.split() for line in ("a 0 0 b word 1.5 0 1.5", "b 0 a 0 word 1.5 0 1.5")]
        stats = {"max_candidates": 0, "outside_cluster": 0}
        self.assertEqual(clunits.select_clunits(db, rows, stats), [80, 0])
        self.assertEqual(stats, {"max_candidates": 81, "outside_cluster": 1})
        # The tree still decides when the continuation advantage vanishes.
        ranges[-1, 0] = n
        db["contiguous"][-1] = False
        self.assertEqual(clunits.select_clunits(db, rows, stats), [0, 0])

    def test_mixed_joins_match_brute_force(self):
        rng = np.random.default_rng(815)
        idx = np.arange(600)
        ranges = np.column_stack((idx // 20, idx, idx + 1, idx * 0))
        contexts = rng.integers(1, 4, size=(len(idx), 5))
        db = {"contiguous": idx % 20 != 0, "contexts": contexts}
        for key in ("internal", "boundary"):
            db[key] = {"ranges": ranges, "join": rng.standard_normal((len(idx), 2, 6))}
        previous, current = idx[contexts[:, 2] == 1], idx[contexts[:, 2] == 2]
        costs = rng.uniform(0, 3, size=len(previous))
        values, back = clunits.join_cost(db, previous, current, costs, [0, 1, 2, 0, 0])
        for col, row in enumerate(current):
            inside = bool(db["contiguous"][row] and contexts[row, 1] == 1)
            vectors = db["internal" if inside else "boundary"]["join"]
            dist = ((vectors[previous, 1] - vectors[row, 0])**2).sum(axis=1)
            joins = dist + (2.3 if inside else 4.3)
            joins[(previous + 1 == row) & (ranges[previous, 0] == ranges[row, 0])] = 0
            ref = costs + joins
            self.assertAlmostEqual(values[col], ref.min())
            self.assertAlmostEqual(ref[back[col]], ref.min())

    def test_catalogue_placeholders_do_not_shift_real_occurrences(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "voice.catalogue"
            path.write_text("EST_Header_End\npau_1 one 0 .1 .2\n0_0 one .2 .3 .4\n"
                            "pau_0 one .4 .5 .6\na_0 two 0 .1 .2\npau_2 two .2 .3 .4\n", encoding="ascii")
            bounds = np.array([[0, 0, 4410], [0, 4410, 8820], [0, 8820, 13230],
                               [1, 0, 4410], [1, 4408, 4410]])
            codes = [0, 0, 0, 1, 0]
            ids = clunits.catalogue_ids(path, ["one", "two"], ["pau", "a"], bounds, codes)
            np.testing.assert_array_equal(ids, [1, -1, 0, 0, -1])
            with self.assertRaises(ValueError):
                clunits.catalogue_ids(path, ["two", "one"], ["pau", "a"], bounds, codes)


class MultisynTests(unittest.TestCase):
    def test_existing_voice_indexes_its_saved_utterances_only_once(self):
        def reindex(work, *, prepare):
            self.assertFalse(prepare)
            (work / "diphones.tsv").write_text("one\tpau\tp1\t0.21\t0.32\n", encoding="ascii")

        with tempfile.TemporaryDirectory() as temp, patch.object(multisyn, "index_diphones",
                                                               side_effect=reindex) as build:
            root = Path(temp)
            expected = [("one", "pau", "p1", 0.21, 0.32)]
            self.assertEqual(list(multisyn.diphones(root)), expected)
            self.assertEqual(list(multisyn.diphones(root)), expected)
            build.assert_called_once_with(root, prepare=False)

    def test_no_beam_on_any_profile(self):
        with patch.dict(sys.modules, {"voice": SimpleNamespace(PREFIX="fake")}):
            for profile in ("basic", "standard", "high", "maximum"):
                scheme = multisyn.runtime_scheme(None, profile)
                self.assertEqual([form for form in scheme if "_pruning_beam" in form], [
                    "(du_voice.set_ob_pruning_beam fvb_du -1)",
                    "(du_voice.set_pruning_beam fvb_du -1)"])

    def test_final_diphones_include_split_pauses(self):
        source = {"files": ["one"], "inventory": {"a": "p1"}}
        voice = SimpleNamespace(PREFIX="fake", load_json=lambda _: source, read_labels=None)
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"voice": voice}):
            root = Path(temp)
            (root / "diphones.tsv").write_text("one\tpau\tpau\t0.06\t0.21\none\tpau\tp1\t0.21\t0.32\n",
                                                encoding="ascii")
            output = root / "units.jsonl"
            self.assertEqual(unit_index(root, root, "multisyn", output), 2)
            self.assertIn('"pau_pau"', output.read_text(encoding="utf-8"))
            self.assertIn('"pau_p1"', output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
