"""Reconstruct complete acoustic phrases from the recordings selected by Festival."""

import argparse
from math import ceil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .acoustic import CONTROL_COUNT, frame_positions, frame_units, selected_recordings, timing_controls
from .coarticulation import interpolate, make_batch, progress, reconstruction_error, training_examples
from .vocoder import MELS, PHRASE_MODEL_VERSION

DIM = 160
TIMING_DIM = 96
FLOW_STEPS = 5
FRAME_NOISE = .35
RECORDING_WEIGHT = .28


class TemporalLayer(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation, groups=8, dilation=dilation)
        self.mix = nn.Conv1d(width, width, 1)

    def forward(self, sequence):
        values = self.norm(sequence.transpose(1, 2)).transpose(1, 2)
        return sequence + .45 * self.mix(F.silu(self.conv(values)))


class TimingPlanner(nn.Module):
    def __init__(self, phones):
        super().__init__()
        self.phone = nn.Embedding(phones, 24)
        self.start = nn.Conv1d(24 + 8, TIMING_DIM, 3, padding=1)
        self.context = nn.Sequential(*(TemporalLayer(TIMING_DIM, step) for step in (1, 2, 4, 2)))
        self.end = nn.Conv1d(TIMING_DIM, 1, 1)
        nn.init.zeros_(self.end.weight)
        nn.init.zeros_(self.end.bias)

    def forward(self, labels, recorded):
        features = torch.cat((self.phone(labels), recorded), dim=-1).transpose(1, 2)
        return self.end(self.context(self.start(features)))[:, 0]


class PhraseModel(nn.Module):
    acoustic_version = PHRASE_MODEL_VERSION

    def __init__(self, phone_count):
        super().__init__()
        self.phone = nn.Embedding(phone_count, 32)
        self.source = nn.Conv1d(MELS + CONTROL_COUNT + 32, DIM, 5, padding=2)
        self.encoder = nn.Sequential(*(TemporalLayer(DIM, step) for step in (1, 2, 4, 8, 16, 8, 4)))
        self.norm = nn.LayerNorm(DIM)
        self.phrase = nn.MultiheadAttention(DIM, 5, batch_first=True)
        self.mean = nn.Conv1d(DIM, MELS, 1)
        self.state = nn.Conv1d(DIM + MELS + 3, DIM, 3, padding=1)
        self.decoder = nn.Sequential(*(TemporalLayer(DIM, step) for step in (1, 2, 4, 8, 12, 4, 2)))
        self.velocity = nn.Conv1d(DIM, MELS, 1)
        self.timing = TimingPlanner(phone_count)
        self.register_buffer("center", torch.zeros(MELS))
        self.register_buffer("scale", torch.ones(MELS))

    def encode(self, guide, phones, controls, valid=None):
        x = torch.cat(((guide - self.center) / self.scale, self.phone(phones), controls), dim=-1)
        h = self.encoder(self.source(x.transpose(1, 2)))
        # A low-rate view gives the acoustic model context across the entire phrase.
        stride = min(8, h.shape[-1])
        pooled = F.avg_pool1d(h, stride, stride, ceil_mode=True).transpose(1, 2)
        keys = self.norm(pooled)
        mask = None
        if valid is not None:
            mask = F.max_pool1d(valid[:, None], stride, stride, ceil_mode=True)[:, 0] == 0
        summary, _ = self.phrase(keys, keys, keys, key_padding_mask=mask, need_weights=False)
        h = h + .55 * F.interpolate(summary.transpose(1, 2), size=h.shape[-1], mode="linear", align_corners=False)
        return h, self.mean(h).transpose(1, 2)

    def flow(self, state, time, context):
        schedule = torch.stack((time, torch.sin(torch.pi * time), torch.cos(torch.pi * time)), dim=1)
        schedule = schedule[:, :, None].expand(-1, -1, state.shape[1])
        values = torch.cat((state.transpose(1, 2), context, schedule), dim=1)
        return self.velocity(self.decoder(self.state(values))).transpose(1, 2)

    def generate(self, guide, phones, controls, *, steps=FLOW_STEPS, variation=.17, valid=None):
        context, center = self.encode(guide, phones, controls, valid)
        state = center
        if steps:
            generator = torch.Generator(device=guide.device).manual_seed(431)
            random = torch.randn(center.shape, dtype=center.dtype, device=center.device, generator=generator)
            state = state + variation * random
            for i in range(steps):
                time = torch.full((len(guide),), i / steps, dtype=state.dtype, device=state.device)
                first = self.flow(state, time, context)
                middle = self.flow(state + first / (2 * steps), time + 1 / (2 * steps), context)
                state = state + middle / steps
        mel = state.clamp(-6, 6) * self.scale + self.center
        # Retain recorded articulation away from a switch. Use the learned phrase through the transition.
        distance = (controls[..., 8:9] / .22).clamp(0, 1)
        weight = RECORDING_WEIGHT * (.10 + .90 * distance.square() * (3 - 2 * distance))
        return torch.lerp(mel, guide, weight)


def unit_features(units):
    length, _, half, stress, begins, ends, switch, period = units.T
    voiced = period > 0
    frequency = np.where(voiced, np.log(155 / np.maximum(period, 1)), 0)
    return np.column_stack((np.log(np.maximum(length, 1) / 1000), half, stress, begins, ends,
                            switch, voiced, frequency)).astype(np.float32)


def duration_pairs(bank):
    with np.load(bank, allow_pickle=False) as data:
        ranges, phones, flags, donors, bounds, held_out = (
            data[key] for key in ("ranges", "phones", "flags", "donors", "bounds", "held_out"))
    train, validate = [], []
    for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        if end - start < 4:
            continue
        original = ranges[start:end]
        selected = ranges[donors[start:end]]
        first = original[:, 2] - original[:, 1]
        second = selected[:, 2] - selected[:, 1]
        switches = np.r_[False, (selected[1:, 0] != selected[:-1, 0]) |
                         (np.abs(selected[1:, 1] - selected[:-1, 2]) > 2)]
        units = np.column_stack((second, phones[start:end], flags[start:end], switches, selected[:, 3]))
        error = np.clip(np.log(np.maximum(1, first) / np.maximum(1, second)), -1.2, 1.2).astype(np.float32)
        (validate if held_out[i] else train).append((units[:, 1], unit_features(units), error))
    return train, validate


def duration_batch(examples, device):
    width = max(len(item[0]) for item in examples)
    content = []
    for labels, features, expected in examples:
        after = width - len(labels)
        content.append((np.pad(labels, (0, after)), np.pad(features, ((0, after), (0, 0))),
                        np.pad(expected, (0, after)), np.arange(width) < len(labels)))
    return tuple(torch.as_tensor(np.stack(column), device=device, dtype=dtype) for column, dtype in
                 zip(zip(*content), (torch.long, torch.float32, torch.float32, torch.float32)))


def fit_timing(model, bank, rng, device):
    train, validate = duration_pairs(bank)
    if not train or not validate:
        return {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
    for epoch in range(22):
        for ids in np.array_split(rng.permutation(len(train)), ceil(len(train) / 24)):
            labels, reference, expected, valid = duration_batch([train[i] for i in ids], device)
            forecast = model(labels, reference)
            loss = (F.smooth_l1_loss(forecast, expected, reduction="none", beta=.22) * valid).sum() / valid.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in {0, 10, 21}:
            progress("Learning timing from continuous recorded phrases", done=epoch + 1, total=22)
    with torch.inference_mode():
        errors = []
        for start in range(0, len(validate), 16):
            labels, reference, expected, valid = duration_batch(validate[start:start + 16], device)
            predicted = model(labels, reference)
            errors.append((float((expected.abs() * valid).sum()), float(((predicted - expected).abs() * valid).sum()),
                           int(valid.sum())))
    baseline, learned, count = np.asarray(errors).sum(0)
    if learned >= baseline:
        nn.init.zeros_(model.end.weight)
        nn.init.zeros_(model.end.bias)
    return {"recorded_timing_error": round(baseline / count, 4), "learned_timing_error": round(learned / count, 4)}


def adjust_lengths(units, forecast):
    out = units.copy()
    speech = units[:, 1] != 0
    length = units[speech, 0]
    if not len(length):
        return out
    corrected = ((length - 1) * np.exp(np.clip(.56 * forecast[speech], -.32, .35)))
    budget = int(np.sum(length) - len(length))
    if not budget or corrected.sum() <= 0:
        return out
    expected = corrected * (budget / corrected.sum())
    whole = np.floor(expected).astype(np.int64)
    rest = budget - int(whole.sum())
    order = np.argsort(whole - expected, kind="stable")
    whole[order[:rest]] += 1
    out[speech, 0] = whole + 1
    return out


def mapped_positions(original, adapted):
    before = np.r_[0, np.cumsum(original)]
    _, _, owner, progress = frame_units(adapted)
    return before[owner] + original[owner] * progress


def phrase_ranges(units, phrases):
    for begin, end in zip(phrases, np.r_[phrases[1:], len(units)]):
        # Leave the explicit pause after a phrase on the original timeline.
        if end != len(units) and units[end - 1, 1] == 0 and not units[end - 1, 6]:
            end -= 1
        if begin < end:
            yield begin, end


@torch.inference_mode()
def plan_durations(timing, units, phrases):
    device = next(timing.parameters()).device
    durations = units[:, 0].copy()
    for begin, end in phrase_ranges(units, phrases):
        phrase = units[begin:end]
        label = torch.as_tensor(phrase[:, 1].copy(), device=device).unsqueeze(0)
        source = torch.as_tensor(unit_features(phrase), device=device).unsqueeze(0)
        forecast = timing(label, source)[0].cpu().numpy()
        durations[begin:end] = adjust_lengths(phrase, forecast)[:, 0]
    return durations


@torch.inference_mode()
def reconstruct(model, pcm, spans, origins, units, phrases, *, steps=FLOW_STEPS, variation=.17):
    device = model.center.device
    edges = np.r_[0, np.cumsum(units[:, 0])]
    size = int(edges[-1])
    result = np.full((len(frame_positions(size)), MELS), np.log(1e-7), dtype=np.float32)
    positions = frame_positions(size)
    durations = plan_durations(model.timing, units, phrases)
    planned_phrases = []
    selected_positions = []
    for begin, end in phrase_ranges(units, phrases):
        planned = units[begin:end].copy()
        planned[:, 0] = durations[begin:end]
        sample_map = mapped_positions(units[begin:end, 0], planned[:, 0]) + edges[begin]
        planned_phrases.append((begin, end, planned))
        selected_positions.append(sample_map)
    if not planned_phrases:
        return result
    observed = selected_recordings(pcm, spans, origins, np.concatenate(selected_positions))
    offset = 0
    for (begin, end, planned), source in zip(planned_phrases, selected_positions):
        labels, controls = timing_controls(planned)
        local = observed[offset:offset + len(source)]
        offset += len(source)
        inputs = [torch.as_tensor(data, device=device).unsqueeze(0) for data in (local, labels, controls)]
        mel = model.generate(*inputs, steps=steps, variation=variation)[0].float().cpu().numpy()
        first, last = np.searchsorted(positions, [edges[begin], edges[end]], side="left")
        alignment = (positions[first:last] - edges[begin]) / (positions[1] - positions[0])
        result[first:last] = interpolate(mel, alignment)
    return result


@torch.inference_mode()
def benchmark(model, examples, device):
    results = np.zeros(4)
    for start in range(0, len(examples), 8):
        samples = examples[start:start + 8]
        guide, expected, labels, controls, valid = make_batch(samples, device)
        forecast = model.generate(guide, labels, controls, valid=valid)
        baseline = reconstruction_error(guide, expected, valid, model.scale)
        predicted = reconstruction_error(forecast, expected, valid, model.scale)
        results += len(samples) * np.asarray([float(value) for value in baseline + predicted])
    return results / len(examples)


def fit(corpus, wavs, destination, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(907)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    by_clip = {}
    train, validate, phone_count = training_examples(corpus, wavs, by_clip=by_clip)
    rng = np.random.default_rng(907)
    model = PhraseModel(phone_count).to(device)
    statistics = np.concatenate([example[0][1][::4] for example in train]).astype(np.float32)
    model.center.copy_(torch.from_numpy(statistics.mean(0)).to(device))
    model.scale.copy_(torch.from_numpy(np.maximum(statistics.std(0), .5)).to(device))
    del statistics
    timing = fit_timing(model.timing, corpus, rng, device)

    size = 16 if device.type == "cuda" else 8
    steps = (len(train) + size - 1) // size
    epochs = min(80, max(24, ceil(1700 / steps)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.0012, epochs=epochs,
                                                   steps_per_epoch=steps, pct_start=.13)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best = None
    for epoch in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(train)), steps):
            batch = [train[i][int(rng.random() < .18)] for i in ids]
            guide, expected, labels, controls, valid = make_batch(batch, device, rng)
            time = torch.rand(len(guide), device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                context, prediction = model.encode(guide, labels, controls, valid)
                target = (expected - model.center) / model.scale
                start = prediction.detach().float() + FRAME_NOISE * torch.randn_like(target)
                trajectory = start + time[:, None, None] * (target - start)
                velocity = model.flow(trajectory, time, context)
            error, motion = reconstruction_error(prediction * model.scale + model.center, expected,
                                                 valid, model.scale)
            residual = F.smooth_l1_loss(velocity.float(), target - start, reduction="none", beta=.28)
            flow = (residual.mean(-1) * valid).sum() / valid.sum().clamp_min(1)
            (.82 * error + .35 * motion + flow).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
            schedule.step()
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            model.eval()
            baseline, raw_motion, predicted, motion = benchmark(model, validate, device)
            progress("Learning complete acoustic phrases", done=epoch + 1, total=epochs,
                     input_error=round(float(baseline), 4), reconstruction_error=round(float(predicted), 4))
            score = predicted + .40 * motion
            if best is None or score < best[0]:
                best = (score, baseline, raw_motion, predicted, motion,
                        {name: tensor.detach().cpu().contiguous().clone()
                         for name, tensor in model.state_dict().items()})
    _, baseline, raw_motion, predicted, motion, weights = best
    from .voice_vocoder import adapt

    model.load_state_dict(weights)
    vocoder_weights, vocoder_metrics = adapt(model.eval(), corpus, wavs, by_clip, device)
    weights.update(vocoder_weights)
    staged = destination.with_suffix(".part")
    save_file(weights, staged, metadata={"version": PHRASE_MODEL_VERSION})
    staged.replace(destination)
    progress("Trained from whole recorded utterances", acoustic_model=PHRASE_MODEL_VERSION,
             held_out_clips=len(validate), input_error=round(float(baseline), 4),
             reconstruction_error=round(float(predicted), 4),
             input_motion_error=round(float(raw_motion), 4), motion_error=round(float(motion), 4),
             **timing, **vocoder_metrics)


def load_model(path, device):
    from .vocoder import FFT, HOP
    from vocos.heads import ISTFTHead

    weights = load_file(path)
    head = weights.pop("voice_head.weight", None)
    bias = weights.pop("voice_head.bias", None)
    model = PhraseModel(len(weights["phone.weight"]))
    model.load_state_dict(weights)
    if head is not None and bias is not None:
        model.waveform_head = ISTFTHead(512, FFT, HOP, padding="center")
        model.waveform_head.out.load_state_dict({"weight": head, "bias": bias})
    return model.eval().to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("wavs", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    fit(args.corpus, args.wavs, args.destination, args.device)
