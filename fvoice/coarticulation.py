"""Learn to reconstruct continuous speech from Festival's selected recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from .acoustic import CONTROL_COUNT, SOURCE_HOP, frame_units, recording_mel, timing_controls
from .vocoder import COARTICULATION_VERSION, MELS, OUTPUT_RATE

WIDTH = 160
CONTEXT = 76
EPOCHS = 32
WINDOW = 256


class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.normalize = nn.LayerNorm(WIDTH)
        self.temporal = nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * dilation, dilation=dilation, groups=8)
        self.projection = nn.Conv1d(WIDTH, WIDTH, 1)

    def forward(self, values):
        hidden = self.normalize(values.transpose(1, 2)).transpose(1, 2)
        return values + 0.4 * self.projection(F.gelu(self.temporal(hidden)))


class Coarticulation(nn.Module):
    def __init__(self, phone_count):
        super().__init__()
        self.phones = nn.Embedding(phone_count, 32)
        self.input = nn.Conv1d(MELS + CONTROL_COUNT + 32, WIDTH, 3, padding=1)
        self.blocks = nn.Sequential(*(TemporalBlock(step) for step in (1, 2, 4, 8, 16, 2, 1)))
        self.output = nn.Conv1d(WIDTH, MELS, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer("center", torch.zeros(MELS))
        self.register_buffer("scale", torch.ones(MELS))

    def forward(self, mel, phones, controls, *, preserve_centers=False):
        recorded = (mel - self.center) / self.scale
        x = torch.cat((recorded, self.phones(phones), controls), dim=-1).transpose(1, 2)
        correction = self.output(self.blocks(self.input(x))).transpose(1, 2)
        # Train on broad context, then concentrate the repair at source changes
        # and retain more of the recorded articulation inside each half-phone.
        reach, floor = (0.28, 0.06) if preserve_centers else (0.54, 0.19)
        proximity = torch.exp(-((controls[..., 8:9] / reach) ** 2))
        blend = floor + (1 - floor) * proximity
        if preserve_centers:
            blend *= torch.where(controls[..., 4:5].abs() > 0.37, 1.0, 0.62)
        return mel + correction.clamp(-3.5, 3.5) * self.scale * blend


def interpolate(mel, frames):
    frames = np.clip(frames, 0, len(mel) - 1)
    left = frames.astype(np.int64)
    fraction = (frames - left).astype(np.float32)[:, None]
    return mel[left] + fraction * (mel[np.minimum(left + 1, len(mel) - 1)] - mel[left])


def paired_example(mels, ranges, phones, flags, gold, donors):
    recorded = ranges[donors]
    true = ranges[gold]
    lengths = true[:, 2] - true[:, 1]
    edges, positions, owner, progress = frame_units(lengths)
    donor_lengths = recorded[:, 2] - recorded[:, 1]
    true_source = (true[owner, 1] + positions - edges[owner]) / SOURCE_HOP
    expected = interpolate(mels[true[0, 0]], true_source)
    sources = recorded[owner, 0]
    local_frames = (recorded[owner, 1] + progress * donor_lengths[owner]) / SOURCE_HOP
    guide = np.empty_like(expected)
    for source in np.unique(sources):
        bins = np.flatnonzero(sources == source)
        guide[bins] = interpolate(mels[source], local_frames[bins])
    switches = np.r_[False, (recorded[1:, 0] != recorded[:-1, 0]) |
                     (np.abs(recorded[1:, 1] - recorded[:-1, 2]) > 2)]
    units = np.column_stack((lengths, phones[gold], flags[gold], switches, recorded[:, 3]))
    labels, controls = timing_controls(units)
    return guide.astype(np.float16), expected.astype(np.float16), labels.astype(np.int16), controls.astype(np.float16)


def progress(stage, **fields):
    print(json.dumps({"stage": stage, **fields}), flush=True)


def training_examples(corpus, wavs, *, by_clip=None):
    with np.load(corpus, allow_pickle=False) as file:
        files, ranges, phones, flags, donors, bounds, held_out, count = (
            file[key] for key in ("files", "ranges", "phones", "flags", "donors", "bounds", "held_out", "phone_count"))
    mels = []
    for index, name in enumerate(files):
        speech, rate = sf.read(wavs / (name + ".wav"), dtype="float32")
        if rate != OUTPUT_RATE or speech.ndim != 1:
            raise ValueError("The prepared voice needs mono speech at 22,050 Hz.")
        mels.append(recording_mel(speech))
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(files):
            progress("Analyzing continuous speech for coarticulation", done=index + 1, total=len(files))
    train, validate = [], []
    rng = np.random.default_rng(907)
    for clip, (first, last) in enumerate(zip(bounds[:-1], bounds[1:])):
        if last - first < 4:
            continue
        gold = np.arange(first, last)
        alternate = donors[first:last]
        pair = paired_example(mels, ranges, phones, flags, gold, alternate)
        if by_clip is not None:
            by_clip[clip] = pair
        if held_out[clip]:
            validate.append(pair)
        else:
            alternate_take = np.where((np.cumsum(rng.random(len(gold)) < .20) % 2).astype(bool), alternate, gold)
            train.append((pair, paired_example(mels, ranges, phones, flags, gold, alternate_take)))
    if not train or not validate:
        raise ValueError("There is too little aligned speech to fit the coarticulation model.")
    return train, validate, int(count)


def make_batch(examples, device, rng=None):
    width = min(WINDOW, max(len(data[0]) for data in examples))
    batch = []
    for guide, expected, labels, controls in examples:
        remaining = max(0, len(guide) - width)
        start = rng.integers(remaining + 1) if rng is not None else remaining // 2
        indexes = start + np.arange(width)
        valid = indexes < len(guide)
        indexes = np.minimum(indexes, len(guide) - 1)
        batch.append((guide[indexes], expected[indexes], labels[indexes], controls[indexes], valid))
    return tuple(torch.as_tensor(np.stack(column), dtype=dtype, device=device) for column, dtype in
                 zip(zip(*batch), (torch.float32, torch.float32, torch.long, torch.float32, torch.float32)))


def reconstruction_error(predicted, expected, valid, scale):
    residual = (predicted.float() - expected) / scale
    error = (residual.abs().mean(-1) * valid).sum() / valid.sum().clamp_min(1)
    changes = error.new_zeros(())
    for offset, weight in ((1, 0.55), (4, 0.28), (10, 0.17)):
        if residual.shape[1] > offset:
            pairs = valid[:, offset:] * valid[:, :-offset]
            delta = residual[:, offset:] - residual[:, :-offset]
            changes += weight * (delta.abs().mean(-1) * pairs).sum() / pairs.sum().clamp_min(1)
    return error, changes


@torch.inference_mode()
def benchmark(model, examples, device):
    totals = np.zeros(4)
    for start in range(0, len(examples), 8):
        group = examples[start:start + 8]
        guide, expected, phones, controls, valid = make_batch(group, device)
        restored = model(guide, phones, controls, preserve_centers=True)
        a = reconstruction_error(guide, expected, valid, model.scale)
        b = reconstruction_error(restored, expected, valid, model.scale)
        totals += len(group) * np.asarray([float(value) for value in a + b])
    return totals / len(examples)


def fit(corpus, wavs, destination, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(907)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train, validate, phones = training_examples(corpus, wavs)
    rng = np.random.default_rng(907)
    model = Coarticulation(phones).to(device)
    evidence = np.concatenate([example[0][1][::3] for example in train]).astype(np.float32)
    model.center.copy_(torch.from_numpy(evidence.mean(0)).to(device))
    model.scale.copy_(torch.from_numpy(np.maximum(evidence.std(0), .5)).to(device))
    del evidence
    size = 16 if device.type == "cuda" else 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.003)
    steps = (len(train) + size - 1) // size
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.0016, epochs=EPOCHS,
                                                   steps_per_epoch=steps, pct_start=.12)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best = None
    for epoch in range(EPOCHS):
        model.train()
        for batch in np.array_split(rng.permutation(len(train)), steps):
            examples = [train[index][int(rng.random() < 0.36)] for index in batch]
            guide, expected, labels, controls, valid = make_batch(examples, device, rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                predicted = model(guide, labels, controls)
            error, changes = reconstruction_error(predicted, expected, valid, model.scale)
            (error + 0.40 * changes).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
            schedule.step()
        if epoch == 0 or (epoch + 1) % 4 == 0:
            model.eval()
            baseline, raw_motion, fitted, motion = benchmark(model, validate, device)
            score = fitted + 0.40 * motion
            progress("Learning continuous phonetic transitions", done=epoch + 1, total=EPOCHS,
                     input_error=round(float(baseline), 4), reconstruction_error=round(float(fitted), 4))
            if best is None or score < best[0]:
                best = (score, baseline, raw_motion, fitted, motion,
                        {name: tensor.detach().cpu().contiguous().clone() for name, tensor in model.state_dict().items()})
    _, baseline, raw_motion, fitted, motion, weights = best
    staged = destination.with_suffix(".part")
    save_file(weights, staged, metadata={"version": COARTICULATION_VERSION})
    staged.replace(destination)
    progress("Trained coarticulation on natural speech", acoustic_model=COARTICULATION_VERSION, held_out_clips=len(validate),
             input_error=round(float(baseline), 4), reconstruction_error=round(float(fitted), 4),
             input_motion_error=round(float(raw_motion), 4), motion_error=round(float(motion), 4))


def load_model(path, device):
    weights = load_file(path)
    model = Coarticulation(len(weights["phones.weight"]))
    model.load_state_dict(weights)
    return model.eval().to(device)


@torch.inference_mode()
def reconstruct(model, guide, units, phrases, block=512):
    phones, features = timing_controls(units, phrases)
    device = model.center.device
    result = np.empty_like(guide)
    for start in range(0, len(guide), block):
        end = min(start + block, len(guide))
        left, right = max(0, start - CONTEXT), min(len(guide), end + CONTEXT)
        values = [torch.as_tensor(data[left:right], device=device).unsqueeze(0)
                  for data in (guide, phones, features)]
        result[start:end] = model(*values, preserve_centers=True)[0, start - left:end - left].cpu().numpy()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("wavs", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    fit(args.corpus, args.wavs, args.destination, args.device)
