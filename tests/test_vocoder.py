import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch
from vocos.feature_extractors import MelSpectrogramFeatures

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from conditioning import Conditioning
from fvoice.vocoder import DOWN, HOP, UP, condition


class VocoderConditioningTests(unittest.TestCase):
    def test_contiguous_source_matches_vocos_analysis(self):
        rng = np.random.default_rng(42)
        pcm = np.rint(rng.normal(0, 0.1, 18000) * 32768).astype("<i2")
        audio = pcm.astype(np.float32) / 32768
        path = Conditioning(None, {}, [])
        path.add_span(audio, 0, len(audio))

        mel, _ = condition(np.concatenate(path.blocks), np.asarray(path.spans))
        official = MelSpectrogramFeatures()(torch.from_numpy(resample_poly(audio, UP, DOWN))[None])[0].T.numpy()
        # Compare windows with full recorded context. The app uses silence padding at utterance ends.
        np.testing.assert_allclose(mel[2:len(official) - 2], official[2:-2], atol=2e-5, rtol=0)

    def test_a_source_phase_jump_does_not_create_a_broadband_burst(self):
        audio = (0.65 * np.cos(np.arange(8820) * 2 * np.pi * 180 / 22050)).astype(np.float32)
        path = Conditioning(None, {}, [])
        path.add_span(audio, 0, len(audio))
        path.add_span(-audio, 0, len(audio))

        mel, _ = condition(np.concatenate(path.blocks), np.asarray(path.spans))
        hard_cut = torch.from_numpy(resample_poly(np.r_[audio, -audio], UP, DOWN))[None]
        discontinuous = MelSpectrogramFeatures()(hard_cut)[0].T.numpy()
        join = len(audio) * UP // DOWN // HOP
        high_band = np.s_[join - 1:join + 3, 75:]
        self.assertLess(float(mel[high_band].max()), float(discontinuous[high_band].max()) - 3.0)


if __name__ == "__main__":
    unittest.main()
