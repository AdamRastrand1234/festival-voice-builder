"""Learn the phonetic timing used to render the selected recordings."""

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from .coarticulation import progress
from .phrase_model import PhraseModel, TimingPlanner, fit_timing, plan_durations
from .source_wave import guide_waveform
from .vocoder import RECORDING_MODEL_VERSION


class RecordingVoice(nn.Module):
    acoustic_version = RECORDING_MODEL_VERSION

    def __init__(self, phone_count):
        super().__init__()
        self.timing = TimingPlanner(phone_count)

    def render(self, pcm, spans, units, phrases, decoder):
        durations = plan_durations(self.timing, units, phrases)
        guide = guide_waveform(pcm, spans, units, durations)
        return decoder.render(guide) if decoder is not None else guide


def load_model(path, device):
    with safe_open(path, framework="pt", device="cpu") as data:
        phone_count = data.get_slice("timing.phone.weight").get_shape()[0]
    model = RecordingVoice(phone_count)
    model.load_state_dict(load_file(path))
    return model.eval().to(device)


def fit(corpus, destination, device=None, timing_from=None):
    torch.manual_seed(907)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with np.load(corpus, allow_pickle=False) as data:
        count = int(data["phone_count"])
    timing = PhraseModel(count).timing
    old = load_file(timing_from) if timing_from else {}
    if "timing.phone.weight" in old and len(old["timing.phone.weight"]) == count:
        timing.load_state_dict({name[7:]: value for name, value in old.items() if name.startswith("timing.")})
        progress("Retaining this voice's trained timing")
        timing_metrics = {}
    else:
        timing_metrics = fit_timing(timing.to(device), corpus, np.random.default_rng(907), device)
    weights = {f"timing.{name}": value.detach().cpu().contiguous() for name, value in timing.state_dict().items()}
    staged = destination.with_suffix(".pending")
    save_file(weights, staged, metadata={"version": RECORDING_MODEL_VERSION})
    staged.replace(destination)
    progress("Trained Neural Unit Selection from the original recordings", acoustic_model=RECORDING_MODEL_VERSION,
             **timing_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--timing-from", type=Path)
    args = parser.parse_args()
    fit(args.corpus, args.destination, args.device, args.timing_from)
