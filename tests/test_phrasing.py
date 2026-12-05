"""Signal-level regression tests for phrase-wide voiced rendering."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from neural import repair_windows
from phrasing import render_phrase


class PhraseTests(unittest.TestCase):
    def setUp(self):
        samples = np.arange(13000)
        periods = (176, 108)
        self.tracks = [np.arange(0, len(samples), period) for period in periods]
        self.waves = [(0.55 * np.cos(2 * np.pi * samples / period)).astype(np.float32) for period in periods]
        self.units = np.asarray([[0, 3100, 5000, 176], [0, 5000, 7100, 176],
                                 [1, 1900, 3800, 108], [1, 3800, 6000, 108]])
        self.targets = np.log([[0.11, 176, 0.4], [0.11, 176, 0.4], [0.11, 108, 0.4], [0.11, 108, 0.4]])
        self.levels = np.log(np.full(4, 0.4))
        self.timbre = np.zeros((3, 22))
        self.original = np.concatenate([self.waves[clip][first:last] for clip, first, last, _ in self.units])

    @staticmethod
    def pitch_step(waveform, join):
        local = waveform[join - 760:join + 760]
        peaks = (local[1:-1] >= local[:-2]) & (local[1:-1] > local[2:]) & (local[1:-1] > 0.39)
        return max(abs(np.diff(np.log(np.diff(np.flatnonzero(peaks))))))

    def test_voice_is_retimed_across_the_splice(self):
        self.timbre[1] = np.linspace(-0.45, 0.45, 22)
        result, lengths, joined, stats = render_phrase(self.units, self.targets, self.levels, self.timbre,
                                                        self.waves.__getitem__, self.tracks.__getitem__)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(len(result), sum(lengths))
        self.assertEqual(stats["retimed_units"], 4)
        self.assertGreater(stats["pitch_synchronous_samples"], 0.85 * len(result))
        self.assertLess(self.pitch_step(result, sum(lengths[:2])), 0.65 * self.pitch_step(self.original, 4000))
        boundaries, repairs, synchronized = repair_windows(self.units, lengths, joined)
        self.assertEqual((len(boundaries), len(repairs), synchronized), (1, 0, 1))

    def test_aperiodic_audio_keeps_recorded_timing(self):
        units = self.units.copy()
        units[:, 3] = 0
        result, lengths, joined, stats = render_phrase(units, self.targets, self.levels, self.timbre,
                                                        self.waves.__getitem__, self.tracks.__getitem__)
        np.testing.assert_array_equal(result, self.original)
        self.assertEqual(stats["retimed_units"], 0)
        boundaries, repairs, synchronized = repair_windows(units, lengths, joined)
        self.assertEqual((len(boundaries), len(repairs), synchronized), (1, 1, 0))

    def test_pitch_markers_alone_do_not_make_noise_periodic(self):
        rng = np.random.default_rng(907)
        noise = [rng.normal(0, 0.1, len(wave)).astype(np.float32) for wave in self.waves]
        result, _, joined, stats = render_phrase(self.units, self.targets, self.levels, self.timbre,
                                                noise.__getitem__, self.tracks.__getitem__)
        original = np.concatenate([noise[clip][first:last] for clip, first, last, _ in self.units])
        np.testing.assert_array_equal(result, original)
        self.assertFalse(joined.any())
        self.assertEqual(stats["pitch_synchronous_samples"], 0)

if __name__ == "__main__":
    unittest.main()
