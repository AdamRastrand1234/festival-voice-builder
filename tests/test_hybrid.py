"""Regression tests for the hybrid engine. No voice files or Festival process required."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import hybrid
from unit_analysis import edge_features
from hybrid_selection import (assemble, pause_cut, phone_distances, prepare_selection,
                              select_units, splice, transitions, word_positions)


class TrainingTests(unittest.TestCase):
    def test_phrase_context_stops_at_clip_boundaries(self):
        phones = np.ones((12, 5), np.int32)
        phones[2:4, 2] = 0
        flags = np.zeros((12, 4), np.int8)
        together = hybrid.phrase_predictors(phones, flags, np.repeat([2, 4], 6))
        separate = np.vstack([hybrid.phrase_predictors(phones[i:i + 6], flags[i:i + 6])
                              for i in (0, 6)])
        np.testing.assert_array_equal(together, separate)

    def test_early_stopping_restores_best_weights_and_excludes_validation_clips(self):
        rng = np.random.default_rng(16)
        clips = np.repeat(np.arange(11), 4)
        context = rng.integers(0, 3, size=(len(clips), 5))
        flags = rng.integers(0, 2, size=(len(clips), 4))
        target = rng.random((len(clips), 6), dtype=np.float32)
        held_out = np.isin(clips, [0, 10])
        target[held_out] = 100
        target[1::2, 1] = 0
        inputs = (context, flags, target, clips, 3, 8)

        def score(features, flags, normalized, test, count, weights, biases):
            np.testing.assert_array_equal(test, np.flatnonzero(held_out))
            np.testing.assert_allclose(normalized[1::2, 1], 0, atol=1e-5)
            return next(errors)

        errors = iter([1.0, 0.5] + [0.8] * hybrid.PATIENCE)
        with patch.object(hybrid, "validation_error", score):
            w, b, mean, scale, metrics = hybrid.fit(*inputs, hybrid.MAX_EPOCHS)
        self.assertEqual(metrics["epochs_trained"], 2 + hybrid.PATIENCE)
        self.assertEqual(metrics["validation_clips"], 2)
        self.assertEqual(metrics["best_epoch"], 2)
        self.assertEqual(metrics["validation_rmse"], 0.5)
        self.assertLess(float(mean.max()), 1)
        self.assertTrue(np.all(scale > 0))
        errors = iter([1.0, 0.5])
        with patch.object(hybrid, "validation_error", score):
            best_w, best_b, *_ = hybrid.fit(*inputs, 2)
        for actual, expected in zip(w + b, best_w + best_b, strict=True):
            np.testing.assert_array_equal(actual, expected)


class SelectionTests(unittest.TestCase):
    def test_block_search_matches_all_pairs(self):
        rng = np.random.default_rng(75)
        indices = np.arange(2400)
        ranges = np.column_stack((indices // 40, indices, indices + 1, indices * 0))
        edges = rng.normal(size=(len(indices), 2, 5)).astype(np.float32)
        db = {"ranges": ranges, "join": edges}
        for count in (1, 11, 150, 730):
            previous = np.sort(rng.choice(indices, count, replace=False))
            current = np.sort(rng.choice(indices, 1070, replace=False))
            costs = rng.random(count) * 4
            best, path = transitions(db, previous, current, costs, 1.4)
            delta = edges[previous, None, 1].astype(float) - edges[current, 0]
            full = 1.4 + np.sum(delta**2, axis=-1)
            adjacent = ((previous[:, None] + 1 == current)
                        & (ranges[previous, None, 0] == ranges[current, 0]))
            full[adjacent] = 0
            full += costs[:, None]
            np.testing.assert_allclose(best, full.min(axis=0), rtol=2e-6, atol=1e-5)
            np.testing.assert_allclose(full[path, np.arange(len(current))], full.min(axis=0),
                                       rtol=2e-6, atol=1e-5)

    def test_contiguous_candidate_outside_top_64_wins(self):
        indices = np.arange(132)
        db = {
            "ranges": np.column_stack((indices // 2, indices, indices + 1, indices * 0)),
            "joins": np.zeros((132, 2, 3)), "features": np.zeros((132, 25)),
            "contexts": np.ones((132, 5), int), "flags": np.zeros((132, 4), int),
        }
        db["flags"][1::2, 0] = 1
        db["features"][-2, 3:] = 0.25
        db["features"][1:-1:2, 3:] = 4
        prepare_selection(db, 2)
        path = select_units(db, db["contexts"][:2], db["flags"][:2], np.zeros((2, 25)))
        self.assertEqual(path, [130, 131])

    def test_interpolated_pitch_is_not_assumed_to_be_voiced(self):
        x = np.sin(np.arange(2048) * (2 * np.pi / 140)).astype(np.float32)
        original = x.copy()
        period, voicing, level = edge_features(x, 1024, 145)
        self.assertAlmostEqual(period, 140, delta=1)
        self.assertGreater(voicing, 0.9)
        self.assertLess(level, 0)
        np.testing.assert_array_equal(x, original)
        self.assertEqual(edge_features(np.zeros_like(x), 1024, 145)[1], 0)

    def test_phone_cost_and_word_context(self):
        distance = phone_distances(["pau", "a", "aː", "s"])
        self.assertEqual(distance[1, 1], 0)
        self.assertLess(distance[1, 2], distance[1, 3])
        self.assertEqual(distance[1, 0], 1)
        np.testing.assert_array_equal(distance, distance.T)
        flags = word_positions(np.array(["a", "b", "b", "b", "c"]))
        np.testing.assert_array_equal(flags[::2], [[1, 1], [1, 0], [0, 0], [0, 1], [1, 1]])
        np.testing.assert_array_equal(flags[::2], flags[1::2])

    def test_sentence_cuts_stay_inside_pause(self):
        tail = np.zeros(4000, dtype=np.int16)
        tail[:200] = 3000
        tail[1000:] = 9000
        self.assertEqual(pause_cut(tail, 700), 200)
        self.assertEqual(pause_cut(tail, 0), 0)
        self.assertLess(pause_cut(tail, 100), 100)

    def test_contiguous_audio_is_bit_exact(self):
        samples = np.arange(-32768, 32768, dtype=np.int16)
        units = np.array([[0, 0, 100, 0], [0, 100, 31000, 50], [0, 31000, len(samples), 163]])
        pcm = assemble(units, lambda _: samples.astype(np.float32) / 32768)
        np.testing.assert_array_equal(pcm, samples)

    def test_short_splices_fit_between_neighboring_cuts(self):
        rng = np.random.default_rng(3)
        for room in (0, 1, 3, 4, 5, 15, 110, 340):
            size = max(1, 2 * room)
            x, y = rng.uniform(-1, 1, size=(2, size)).astype(np.float32)
            end, start, blend = splice(x, size, y, 0, 150, room)
            self.assertTrue(size - room <= end <= size)
            self.assertTrue(0 <= start <= room)
            self.assertLessEqual(len(blend), min(room, 88))
            if len(blend):
                self.assertEqual(blend[0], x[end])
                self.assertEqual(blend[-1], y[start - 1])
                self.assertTrue(np.all(np.abs(blend) <= 1))


if __name__ == "__main__":
    unittest.main()
