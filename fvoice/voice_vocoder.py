"""Adapt the waveform decoder to a voice using genuine continuous recordings."""

from copy import deepcopy
from math import ceil, floor

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from .acoustic import SOURCE_HOP, recording_mel
from .coarticulation import interpolate, progress
from .vocoder import DOWN, HOP, OUTPUT_RATE, UP, Vocoder

FRAMES = 92


def spectral_error(audio, reference, windows):
    audio = audio[:, 2 * HOP:-2 * HOP]
    reference = reference[:, 2 * HOP:-2 * HOP]
    score = audio.new_zeros(())
    for size, window in windows.items():
        generated = torch.stft(audio, size, size // 4, window=window, return_complex=True).abs()
        expected = torch.stft(reference, size, size // 4, window=window, return_complex=True).abs()
        level = torch.linalg.vector_norm(expected, dim=(1, 2)).clamp_min(.01)
        linear = torch.linalg.vector_norm(generated - expected, dim=(1, 2)) / level
        logarithmic = F.l1_loss((generated + .006).log(), (expected + .006).log())
        score += .50 * linear.mean() + logarithmic
    return score / len(windows)


@torch.no_grad()
def samples(decoder, acoustic, corpus, wavs, by_clip, rng):
    with np.load(corpus, allow_pickle=False) as data:
        names, held_out, bounds, ranges = (data[key] for key in ("files", "held_out", "bounds", "ranges"))
    pairs = []
    for split, limit in ((False, 144), (True, 32)):
        clips = rng.permutation(np.flatnonzero(held_out == split))
        examples = []
        for index in clips:
            if index not in by_clip:
                continue
            audio, rate = sf.read(wavs / (names[index] + ".wav"), dtype="float32")
            if rate != OUTPUT_RATE or audio.ndim != 1:
                continue
            frames = recording_mel(audio)
            guide, _, labels, controls = by_clip[index]
            offset = ranges[bounds[index], 1] / SOURCE_HOP
            first = max(2, ceil(offset))
            last = min(len(frames) - 2, floor(offset + len(guide))) - FRAMES
            if last < first:
                continue
            at = int(rng.integers(first, last + 1))
            reference = resample_poly(audio, UP, DOWN)[at * HOP:(at + FRAMES - 1) * HOP]
            if len(reference) != (FRAMES - 1) * HOP or np.std(reference) < .003:
                continue
            # Train on restored passages as well as clean analysis, aligned to the same waveform.
            left = max(0, floor(at - offset) - 48)
            right = min(len(guide), ceil(at - offset) + FRAMES + 48)
            inputs = [torch.as_tensor(item[left:right], dtype=dtype, device=decoder.device)[None]
                      for item, dtype in ((guide, torch.float32), (labels, torch.long), (controls, torch.float32))]
            predicted = acoustic.generate(*inputs)[0].cpu().numpy()
            restored = interpolate(predicted, np.arange(at, at + FRAMES) - offset - left)
            mel = np.stack((frames[at:at + FRAMES].T, restored.T))
            latent = decoder.model.backbone(torch.from_numpy(mel).to(decoder.device)).cpu()
            examples.append((latent, torch.from_numpy(reference.copy())))
            if len(examples) == limit:
                break
        pairs.append(examples)
    return pairs


def components(examples, device):
    hidden, audio = zip(*examples)
    return torch.stack(hidden).flatten(0, 1).to(device), torch.stack(audio).to(device)


def decoder_error(output, reference, windows):
    natural = spectral_error(output[::2], reference, windows)
    restored = spectral_error(output[1::2], reference, windows)
    return .45 * natural + .55 * restored


@torch.inference_mode()
def evaluate(head, examples, windows, device):
    error = 0.0
    for at in range(0, len(examples), 6):
        batch = examples[at:at + 6]
        hidden, audio = components(batch, device)
        error += len(batch) * float(decoder_error(head(hidden), audio, windows))
    return error / len(examples)


def adapt(acoustic, corpus, wavs, by_clip, device):
    rng = np.random.default_rng(907)
    decoder = Vocoder(device=device)
    train, validate = samples(decoder, acoustic, corpus, wavs, by_clip, rng)
    if len(train) < 8 or not validate:
        return {}, {"vocoder_adapted": False}
    base = decoder.model.head
    head = deepcopy(base)
    windows = {size: torch.hann_window(size, device=device) for size in (256, 512, 1024)}
    original = evaluate(base, validate, windows, device)
    best = original
    selected = {}
    optimizer = torch.optim.AdamW(head.out.parameters(), lr=3.0e-5, weight_decay=.001)
    epochs = min(9, max(4, 560 // len(train)))
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(train)), (len(train) + 5) // 6):
            latent, audio = components([train[i] for i in ids], device)
            optimizer.zero_grad(set_to_none=True)
            wave = head(latent)
            stability = (head.out.weight - base.out.weight.detach()).square().mean()
            loss = decoder_error(wave, audio, windows) + 8.0 * stability
            loss.backward()
            nn.utils.clip_grad_norm_(head.out.parameters(), 4)
            optimizer.step()
        error = evaluate(head, validate, windows, device)
        if error < best * .998:
            best = error
            selected = {
                "voice_head.weight": head.out.weight.detach().cpu().contiguous().clone(),
                "voice_head.bias": head.out.bias.detach().cpu().contiguous().clone(),
            }
        progress("Adapting the neural waveform decoder to the recording", done=epoch + 1, total=epochs)
    return selected, {"vocoder_adapted": bool(selected), "vocoder_reference_error": round(original, 4),
                      "vocoder_voice_error": round(best, 4)}
