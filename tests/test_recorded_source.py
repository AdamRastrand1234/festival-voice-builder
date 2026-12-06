import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fvoice.recording_codec import HOP, RecordingCodec
from fvoice.source_wave import guide_waveform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from conditioning import Conditioning
from hybrid import select_units


class RecordedSourceTests(unittest.TestCase):
    def test_a_continuous_recording_keeps_its_samples(self):
        pcm = np.arange(-500, 3000, dtype=np.int16)
        spans = np.asarray([[300, 2400, 0]])
        units = np.asarray([[1200, 2, 0, 1, 1, 0, 0, 140], [1200, 2, 1, 1, 0, 1, 0, 140]])

        result = guide_waveform(pcm, spans, units, units[:, 0])

        np.testing.assert_array_equal(result, pcm[300:2700].astype(np.float32) / 32768)

    def test_window_matching_aligns_a_phase_switch_at_the_predicted_time(self):
        length = 4400
        phase = np.arange(2 * length) * (2 * np.pi * 166 / 22050) + .70
        recording = (.35 * np.sin(phase) + .08 * np.sin(2 * phase)).astype(np.float32)
        tape = Conditioning(None, {}, [])
        tape.add_span(recording, 0, length)
        tape.add_span(-recording, length, 2 * length, True)
        units = np.asarray([[length, 2, 0, 1, 1, 0, 0, 133], [length, 2, 1, 1, 0, 1, 1, 133]])
        durations = np.asarray([length + 343, length - 343])

        waveform = guide_waveform(np.concatenate(tape.blocks), np.asarray(tape.spans), units, durations)

        self.assertEqual(len(waveform), 2 * length)
        after = np.max(np.abs(np.diff(waveform[durations[0] - 20:durations[0] + 20])))
        raw = np.abs(recording[length - 1] + recording[length])
        self.assertLess(float(after), float(raw) * .2)

    def test_codec_frame_padding_keeps_the_utterance_length(self):
        codec = RecordingCodec.__new__(RecordingCodec)
        codec.model = SimpleNamespace(decode=lambda **_: SimpleNamespace(audio_values=torch.ones((1, 3 * HOP - 8))))
        self.assertEqual(codec.decode(torch.zeros(1, 2, 3)).shape, (1, 3 * HOP))

    def test_a_large_pitch_jump_can_use_a_compatible_continuation(self):
        context = np.asarray([[1, 1, 2, 1, 1]] * 2)
        flags = np.asarray([[0, 1, 1, 0], [1, 1, 0, 1]])
        features = np.zeros((4, 4))
        features[:, 3] = [0, 1.21, 1.5, 0]
        bank = {"contexts": np.tile(context, (2, 1)), "flags": np.tile(flags, (2, 1)),
                "features": features, "join": np.zeros((4, 2, 2)),
                "ranges": np.asarray([[0, 0, 1000, 140], [0, 1000, 2000, 139],
                                      [1, 0, 1000, 80], [1, 1000, 2000, 80]]),
                "by_phone": {(2, 0): np.asarray([0, 2]), (2, 1): np.asarray([1, 3])}}
        original = select_units(bank, context, flags, np.zeros((2, 4)), 2)
        smoother = select_units(bank, context, flags, np.zeros((2, 4)), 2, keep_source_runs=True)
        self.assertEqual(original, [0, 3])
        self.assertEqual(smoother, [0, 1])

    def test_smoothing_one_switch_does_not_break_an_uninterrupted_recording(self):
        context = np.asarray([[1, 1, 2, 1, 1], [1, 1, 2, 1, 1], [1, 1, 3, 1, 1]])
        flags = np.asarray([[0, 1, 1, 0], [1, 1, 0, 1], [0, 1, 1, 1]])
        features = np.zeros((4, 4))
        features[3, 3] = .55
        bank = {"contexts": context[[0, 1, 2, 1]], "flags": flags[[0, 1, 2, 1]],
                "features": features, "join": np.zeros((4, 2, 2)),
                "ranges": np.asarray([[0, 0, 1000, 140], [0, 1000, 2000, 139],
                                      [1, 0, 1000, 80], [2, 0, 1000, 80]]),
                "by_phone": {(2, 0): np.asarray([0]), (2, 1): np.asarray([1, 3]), (3, 0): np.asarray([2])}}
        original = select_units(bank, context, flags, np.zeros((3, 4)), 2)
        smoother = select_units(bank, context, flags, np.zeros((3, 4)), 2, keep_source_runs=True)
        self.assertEqual(original, [0, 1, 2])
        self.assertEqual(smoother, original)

if __name__ == "__main__":
    unittest.main()
