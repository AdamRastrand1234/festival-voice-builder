import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch
from vocos.feature_extractors import MelSpectrogramFeatures

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from conditioning import Conditioning
from fvoice.acoustic import SOURCE_HOP, frame_positions, recording_mel, selected_recordings
from fvoice.clarity import HOP as CLARITY_HOP, pitch_and_periodicity, restore_clarity, select_centers, spectra
from fvoice.coarticulation import Coarticulation, interpolate, reconstruct
from fvoice.phrase_model import PhraseModel, adjust_lengths, reconstruct as reconstruct_phrase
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

    def test_analysis_uses_the_original_audio_on_both_sides_of_a_source_switch(self):
        rng = np.random.default_rng(42)
        clips = [np.rint(rng.normal(0, .1, 15000) * 32768).astype("<i2").astype(np.float32) / 32768
                 for _ in range(2)]
        path = Conditioning(None, {}, [])
        path.add_span(clips[0], 3000, 9000)
        path.add_span(clips[1], 3500, 9500)
        mel = selected_recordings(np.concatenate(path.blocks), np.asarray(path.spans), np.asarray(path.origins))
        positions = np.minimum(frame_positions(12000), 12000 - 1e-4)
        split = positions < 6000
        expected = np.concatenate((interpolate(recording_mel(clips[0]), (positions[split] + 3000) / SOURCE_HOP),
                                   interpolate(recording_mel(clips[1]), (positions[~split] - 2500) / SOURCE_HOP)))
        np.testing.assert_allclose(mel, expected, atol=2e-5, rtol=0)

    def test_temporal_context_is_preserved_when_rendering_in_blocks(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = Coarticulation(4).eval()
        torch.nn.init.normal_(model.output.weight, std=.01)
        length = 400
        mel = np.random.default_rng(42).normal(-4, 1, (length, 100)).astype(np.float32)
        units = np.asarray([[int(SOURCE_HOP * (length - 1)), 1, 0, 1, 1, 1, 0, 152]], dtype=np.int64)
        whole = reconstruct(model, mel, units, [0], block=length)
        blocks = reconstruct(model, mel, units, [0], block=121)
        np.testing.assert_allclose(whole, blocks, atol=6e-6, rtol=0)

    def test_phrase_timing_keeps_pause_and_total_samples(self):
        units = np.asarray([[1200, 1, 0, 0, 1, 0, 0, 155],
                            [1700, 1, 1, 0, 0, 1, 1, 150],
                            [1100, 0, 0, 0, 0, 0, 0, 0],
                            [1, 2, 0, 1, 1, 0, 0, 160]])
        planned = adjust_lengths(units, np.asarray([.7, -.7, .8, -.9]))
        self.assertEqual(int(planned[:, 0].sum()), int(units[:, 0].sum()))
        np.testing.assert_array_equal(planned[:, 1:], units[:, 1:])
        np.testing.assert_array_equal(planned[2:], units[2:])
        self.assertGreater(planned[0, 0], units[0, 0])
        self.assertGreater(int(planned[:, 0].min()), 0)

    def test_whole_phrase_model_uses_selected_recording_and_keeps_inter_phrase_pause(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = PhraseModel(3).eval()
        recording = (.35 * np.cos(np.arange(4000) * 2 * np.pi * 180 / 22050)).astype(np.float32)
        path = Conditioning(None, {}, [])
        path.add_span(recording, 700, 1400)
        path.add_pause()
        path.add_span(recording, 1800, 2600)
        pause = path.units[0]
        units = np.asarray([[700, 1, 0, 0, 1, 1, 0, 155], pause, [800, 2, 0, 0, 1, 1, 0, 154]])
        positions = frame_positions(units[:, 0].sum())
        arguments = (np.asarray(path.spans), np.asarray(path.origins), units, [0, 2])
        signal = np.concatenate(path.blocks)
        restored, durations = reconstruct_phrase(model, signal, *arguments, include_durations=True)
        quieter = reconstruct_phrase(model, signal // 2, *arguments)
        pause_frames = (positions >= 700) & (positions < 700 + pause[0])
        self.assertTrue(np.all(np.isfinite(restored)))
        self.assertEqual(int(durations.sum()), int(units[:, 0].sum()))
        self.assertEqual(durations[1], pause[0])
        np.testing.assert_allclose(restored[pause_frames], np.log(1e-7), atol=1e-5)
        self.assertGreater(float(np.abs(restored[~pause_frames] - quieter[~pause_frames]).max()), 1e-4)

    def test_clarity_restores_periodic_voice_at_the_existing_pitch(self):
        rng = np.random.default_rng(42)
        rate = 22050
        time = np.arange(rate // 2) / rate
        source = (.20 * np.sin(2 * np.pi * 165 * time) + .11 * np.sin(2 * np.pi * 330 * time)
                  + .07 * np.sin(2 * np.pi * 660 * time)).astype(np.float32)
        voiced = source + rng.normal(0, .13, len(time)).astype(np.float32)
        units = np.asarray([[len(source), 1, 0, 0, 1, 1, 0, 134]])
        spans = np.asarray([[0, len(source), 0]])
        restored = restore_clarity(voiced, source, spans, units, units[:, 0])
        centers = np.arange(CLARITY_HOP * 3, len(time) - CLARITY_HOP * 3, CLARITY_HOP)
        pitch, clarity = pitch_and_periodicity(np.abs(spectra(restored, centers))**2)
        _, before = pitch_and_periodicity(np.abs(spectra(voiced, centers))**2)
        self.assertEqual(len(restored), len(voiced))
        self.assertLess(float(np.median(np.abs(pitch - 165))), .8)
        self.assertGreater(float(np.median(clarity)), float(np.median(before)) + .014)

    def test_clarity_keeps_unvoiced_recordings_and_uses_the_planned_times(self):
        rng = np.random.default_rng(42)
        noise = rng.normal(0, .1, 10520).astype(np.float32)
        spans = np.asarray([[180, 4000, 0], [4700, 5600, 0]])
        units = np.asarray([[4000, 1, 0, 0, 1, 1, 0, 0], [5600, 2, 0, 0, 1, 1, 1, 0]])
        timing = np.asarray([4600, 5000])
        np.testing.assert_array_equal(select_centers([0, 2300, 4600, 7100], spans, units[:, 0], timing),
                                      [180, 2180, 4700, 7500])
        samples = noise[:9600]
        result = restore_clarity(samples, noise, spans, units, timing)
        np.testing.assert_allclose(result, samples, atol=1e-6, rtol=0)

    def test_clarity_reduces_synthetic_noise_in_an_explicit_pause(self):
        rng = np.random.default_rng(42)
        voiced = (.20 * np.sin(np.arange(4500) * (2 * np.pi * 163 / 22050))).astype(np.float32)
        source = np.r_[voiced, np.zeros(1837, dtype=np.float32), voiced]
        samples = source.copy()
        samples[4500:6337] = rng.normal(0, .04, 1837)
        path = Conditioning(None, {}, [])
        path.add_span(voiced, 0, len(voiced))
        path.add_pause()
        path.add_span(voiced, 0, len(voiced))
        unit = [len(voiced), 1, 0, 0, 1, 1, 0, 135]
        units = np.asarray([unit, path.units[0], unit])
        restored = restore_clarity(samples, np.concatenate(path.blocks), np.asarray(path.spans),
                                   units, units[:, 0])
        pause = slice(5020, 5780)
        self.assertLess(float(np.std(restored[pause])), .72 * float(np.std(samples[pause])))

    def test_clarity_smooths_a_timbre_step_inside_the_same_voiced_phone(self):
        middle = CLARITY_HOP * 26
        phase = np.arange(2 * middle) * (2 * np.pi * 167 / 22050)
        amplitude = np.repeat([.06, .12], middle)
        voice = (.22 * np.sin(phase) + amplitude * np.sin(6 * phase)).astype(np.float32)
        path = Conditioning(None, {}, [])
        path.add_span(voice[:middle], 0, middle)
        path.add_span(voice[middle:], 0, middle)
        units = np.asarray([[middle, 1, 0, 0, 1, 0, 0, 132], [middle, 1, 1, 0, 0, 1, 1, 132]])
        pcm, spans = np.concatenate(path.blocks), np.asarray(path.spans)
        smoothed = restore_clarity(voice, pcm, spans, units, units[:, 0])
        centers = middle + CLARITY_HOP * np.arange(-2, 3)

        def jump(samples):
            high_band = np.log(1e-6 + np.mean(np.abs(spectra(samples, centers)[:, 85:102])**2, axis=1))
            return float(np.max(np.abs(np.diff(high_band))))

        self.assertLess(jump(smoothed), .94 * jump(voice))


if __name__ == "__main__":
    unittest.main()
