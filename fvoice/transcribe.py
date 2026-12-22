"""Pianissimo transcription with bounded audio windows and durable results."""

import argparse
from importlib.resources import files
from itertools import chain, islice, pairwise
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from .normalization import NORMALIZATION_VERSION, matching_integer_reading, normalize_clip, oral_integer
from .pianissimo import ASR_RATE, DEVICE_CHOICES, Pianissimo
from .progress import report_range
from .symbols import SYMBOLS

RATE = 22050
WINDOW_SECONDS = 20
CONTEXT_SECONDS = 2
LANGUAGES = "bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
                                     suffix=".part", delete=False) as file:
        temporary = Path(file.name)
        json.dump(value, file, ensure_ascii=False)
    try:
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def progress(stage, done=None, total=None, **details):
    print(json.dumps({"stage": stage, "done": done, "total": total, **details},
                     ensure_ascii=True), flush=True)


def check_spoken_marks(words, audio, offset, model):
    """Recheck active audio hidden behind an automatic punctuation mark."""
    import numpy as np

    # The recognizer can assign punctuation zero duration, even for a dictated word.
    # Check only gaps with at least 200 ms of sound, never infer a word from
    # pause length alone. The extra context helps recognize short words.
    block = RATE // 25
    context = round(1.2 * RATE)
    threshold = max(1e-8, float(np.mean(audio ** 2)) * 0.05)
    for word, following in pairwise(chain(words, [None])):
        mark = word["text"][-1]
        if mark not in ",.?!:;/" or word["tokens"][-1]["text"].strip() != mark:
            continue
        start = round((word["end"] - offset) * RATE)
        end = round((following["start"] - offset) * RATE) if following else len(audio)
        end = min(end, start + context)
        blocks = (end - start) // block
        if blocks < 5:
            continue
        signal = audio[start:start + blocks * block].reshape(blocks, block)
        if np.count_nonzero(np.mean(signal ** 2, axis=1) > threshold) < 5:
            continue
        first = max(0, start - context)
        _, tokens = model.decode([audio[first:start + context]], literal=True)[0]
        overlapping = [token for token in tokens
                       if start <= first + round((token["start"] + token["end"]) * RATE / 2) < end]
        # A neighbouring word can move one 80 ms frame into the gap on
        # the second pass. Allow that boundary shift, never a partial word.
        names = {normalized_word(forms[mark]) for forms in SYMBOLS.values()}
        for count in range(len(overlapping), 0, -1):
            if count < len(overlapping):
                following_token = overlapping[count]
                if first + round(following_token["start"] * RATE) < end - round(0.08 * RATE):
                    break
                if not following_token["token"][:1].isspace():
                    continue
            heard = normalized_word("".join(token["token"] for token in overlapping[:count]))
            if heard not in names:
                continue
            # The language may still be set to auto. Keep the original result
            # and accept this alternative only after language identification.
            word["spoken_mark"] = heard
            heard_end = first + round(overlapping[count - 1]["end"] * RATE)
            word["spoken_end"] = round(offset + min(end, heard_end) / RATE, 6)
            break


def check_spoken_integers(words, audio, offset, model):
    """Recheck a short number span without allowing the decoder to emit digits."""
    context = round(0.20 * RATE)
    checks = []
    for previous, word, following in zip(chain([None], words), words, chain(words[1:], [None])):
        match = oral_integer(word["text"])
        if not match:
            continue
        # A part of a grouped number must go through the ordinary normalizer.
        digits = match[1]
        if (len(digits) == 3 and previous and previous["text"].isdecimal()
                and len(previous["text"]) <= 3):
            continue
        if len(digits) <= 3 and following and (next_number := oral_integer(following["text"])):
            if len(next_number[1]) == 3:
                continue
        start = round((word["start"] - offset) * RATE)
        end = round((word["end"] - offset) * RATE)
        if not RATE // 10 <= end - start <= 4 * RATE:
            continue
        left = round((previous["end"] - offset) * RATE) if previous else 0
        right = round((following["start"] - offset) * RATE) if following else len(audio)
        first = max(0, start - context, min(start, left))
        last = min(len(audio), end + context, max(end, right))
        checks.append((word, first, last))

    for index in range(0, len(checks), 4):
        batch = checks[index:index + 4]
        predictions = model.decode([audio[first:last] for _, first, last in batch],
                                   literal=True, spell_numbers=True)
        for (word, _, _), (text, _) in zip(batch, predictions, strict=True):
            if text.strip():
                word["spoken_integer"] = text.strip()


def words_from_tokens(tokens):
    words = []
    pending = None
    for token in tokens:
        written = token["text"].replace("▁", " ")
        if written[:1].isspace() and pending:
            words.append(pending)
            pending = None
        written = written.strip()
        if not written:
            continue
        if pending is None:
            pending = {"text": written, "start": token["start"], "end": token["end"],
                       "tokens": [token]}
        else:
            pending["text"] += written
            pending["end"] = max(pending["end"], token["end"])
            pending["tokens"].append(token)
    if pending:
        words.append(pending)
    return words


def absolute_tokens(raw, offset, duration):
    tokens = []
    for item in raw:
        start = float(item["start"])
        end = float(item["end"])
        if not (0 <= start <= end and start < duration):
            continue
        written = item.get("token", item.get("text", item.get("word")))
        if not isinstance(written, str):
            raise ValueError(f"Unsupported recognizer timestamp text field: {list(item)}")
        tokens.append({"text": written, "start": round(start + offset, 6),
                       "end": round(min(end, duration) + offset, 6)})
    return tokens


def transcribe(source, output, model, batch, limit=None, report=progress, cancel=None):
    import soundfile as sf

    output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    with sf.SoundFile(str(source)) as audio:
        if audio.samplerate != RATE or audio.channels != 1 or audio.subtype != "PCM_16":
            raise ValueError("Transcription input must be prepared as 22050 Hz mono PCM16.")
        frames = len(audio)
        if limit is not None:
            frames = min(frames, limit * RATE)
        signature = {**model.settings, "frames": frames, "size": source.stat().st_size,
                     "mtime_ns": source.stat().st_mtime_ns, "window_seconds": WINDOW_SECONDS,
                     "context_seconds": CONTEXT_SECONDS, "normalization_version": NORMALIZATION_VERSION}
        signature_path = output / "asr.json"
        if signature_path.is_file() and read_json(signature_path) != signature:
            raise ValueError("The source or transcription settings changed. Start a new preparation.")
        write_json(signature_path, signature)
        stride = RATE * WINDOW_SECONDS
        overlap = RATE * CONTEXT_SECONDS
        count = (frames + stride - 1) // stride
        pending = [index for index in range(count) if not window_path(output, index).is_file()]
        complete = count - len(pending)
        device = model.settings["device"].upper()
        stage = f"Transcribing with Pianissimo on {device}"
        report(stage, complete, count, **model.settings)
        while pending:
            if cancel:
                cancel()
            indexes = pending[:batch]
            ranges = [(max(0, index * stride - overlap),
                       min(frames, (index + 1) * stride + overlap)) for index in indexes]
            chunks = []
            for first, last in ranges:
                audio.seek(first)
                chunks.append(audio.read(last - first, dtype="float32"))
            predictions = model.decode(chunks)
            for index, (first, last), (text, raw_times), chunk in zip(indexes, ranges, predictions,
                                                                    chunks, strict=True):
                tokens = absolute_tokens(raw_times, first / RATE, (last - first) / RATE)
                if text.strip() and not tokens:
                    raise RuntimeError("Pianissimo decoded text without usable token timestamps.")
                words = words_from_tokens(tokens)
                check_spoken_marks(words, chunk, first / RATE, model)
                check_spoken_integers(words, chunk, first / RATE, model)
                write_json(window_path(output, index),
                           {"index": index, "text": text, "words": words})
                complete += 1
            del pending[:len(indexes)]
            report(stage, complete, count,
                   elapsed=round(time.monotonic() - began, 2), **model.settings)


def window_path(output, index):
    return output / f"window-{index:07d}.json"


def read_words(output, language=None):
    previous = None
    previous_raw = None
    for path in sorted(output.glob("window-*.json")):
        window = read_json(path)
        lower = window["index"] * WINDOW_SECONDS
        upper = lower + WINDOW_SECONDS
        for word in window["words"]:
            midpoint = (word["start"] + word["end"]) / 2
            if not lower <= midpoint < upper:
                continue
            raw = normalized_word(word["text"])
            if language and word.get("spoken_integer"):
                spoken = matching_integer_reading(word["text"], word["spoken_integer"], language)
                if spoken:
                    word["text"] = spoken
            if language and "spoken_mark" in word:
                name = SYMBOLS[language][word["text"][-1]]
                if normalized_word(name) == word["spoken_mark"]:
                    word["text"] = (word["text"][:-1] + " " + name).strip()
                    word["end"] = word["spoken_end"]
            if previous:
                earlier = normalized_word(previous["text"])
                current = normalized_word(word["text"])
                if (previous_raw == raw or earlier == current) and word["start"] < previous["end"]:
                    continue
                if word["end"] < previous["start"]:
                    continue
                yield previous
            previous = word
            previous_raw = raw
    if previous:
        yield previous


def normalized_word(text):
    return re.sub(r"[^\w]", "", text.casefold())


def proof_word_agreement(reference, recognized):
    expected = re.findall(r"[^\W_]+", reference.casefold())
    actual = re.findall(r"[^\W_]+", recognized.casefold())
    previous = list(range(len(actual) + 1))
    for row, word in enumerate(expected, 1):
        current = [row]
        for column, heard in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (word != heard)))
        previous = current
    return round(max(0, 1 - previous[-1] / max(1, len(expected))), 3)


def check_speech(model, waveform, reference):
    import soundfile as sf

    with sf.SoundFile(str(waveform)) as audio:
        if not 0 < len(audio) <= RATE * 30:
            raise ValueError("The intelligibility check requires a speech sample under 30 seconds.")
        recognized, _ = model.decode([audio.read(dtype="float32")])[0]
    return {"recognized": recognized, "reference": reference, "agreement": proof_word_agreement(reference, recognized)}


def group_words(words):
    segment = []
    for word in words:
        if segment:
            last = segment[-1]
            duration = last["end"] - segment[0]["start"]
            gap = word["start"] - last["end"]
            ends_sentence = bool(re.search(r"[.!?…][\"”’»)]*$", last["text"]))
            if (duration >= 13 or gap >= 0.60 or
                    (duration >= 1.1 and ends_sentence) or (duration >= 7 and gap >= 0.18)):
                yield segment
                segment = []
        segment.append(word)
    if segment:
        yield segment


def identify_language(segments):
    from langid.langid import LanguageIdentifier, model

    identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    identifier.set_languages(LANGUAGES)
    words = " ".join(" ".join(word["text"] for word in segment) for segment in segments[:40])
    return identifier.classify(words)[0]


class VadProbabilities:
    def __init__(self, values):
        self.values = values

    def reset_states(self):
        self.remaining = iter(self.values)

    def __call__(self, _audio, _rate):
        return next(self.remaining)


def vad_regions(signals, detector, device):
    import numpy as np
    from scipy.signal import resample_poly
    from silero_vad import get_speech_timestamps
    import torch

    samples = [resample_poly(audio.astype(np.float32) / 32768, 320, 441) for audio in signals]
    padded = np.zeros((len(samples), max(map(len, samples))), dtype=np.float32)
    for row, signal in zip(padded, samples, strict=True):
        row[:len(signal)] = signal
    with torch.inference_mode():
        probabilities = detector.audio_forward(torch.from_numpy(padded).to(device), ASR_RATE).cpu().numpy()
    for signal, values in zip(samples, probabilities, strict=True):
        regions = get_speech_timestamps(signal, VadProbabilities(values), sampling_rate=ASR_RATE,
                                        threshold=0.35, min_speech_duration_ms=100,
                                        min_silence_duration_ms=350, speech_pad_ms=120)
        yield [(round(region["start"] * RATE / ASR_RATE), round(region["end"] * RATE / ASR_RATE))
               for region in regions]


def copy_clip(audio, destination, frame_count, cancel):
    import numpy as np
    import soundfile as sf

    container = "RF64" if frame_count * 2 + 4096 >= 2 ** 32 else "WAV"
    peak = 0
    with sf.SoundFile(str(destination), "w", RATE, 1, subtype="PCM_16", format=container) as output:
        remaining = frame_count
        while remaining:
            if cancel:
                cancel()
            block = audio.read(min(remaining, 30 * RATE), dtype="int16")
            if not len(block):
                raise ValueError("The original audio ended inside a training clip.")
            peak = max(peak, int(np.max(np.abs(block.astype(np.int32)))))
            output.write(block)
            remaining -= len(block)
    return peak >= 32


def clip_checkpoint(destination, settings, wav_dir):
    marker = destination / "preparation.json"
    staging = destination / "clips.part"
    if marker.is_file() and read_json(marker) != settings:
        raise ValueError("The clip preparation settings changed. Choose a new preparation directory.")
    if not marker.is_file():
        staging.unlink(missing_ok=True)
        write_json(marker, settings)
    if not staging.is_file():
        return 0, 0
    valid_end = 0
    count = 0
    index = 0
    with staging.open("r+b") as output:
        while raw := output.readline():
            if not raw.endswith(b"\n"):
                break
            try:
                clip_id = json.loads(raw)["id"]
            except (ValueError, KeyError, TypeError):
                break
            if not isinstance(clip_id, str) or not re.fullmatch(r"[a-z0-9-]+-\d{7,}", clip_id):
                break
            if not (wav_dir / (clip_id + ".wav")).is_file():
                break
            count += 1
            index = int(clip_id.rsplit("-", 1)[1])
            valid_end = output.tell()
        output.truncate(valid_end)
    return count, index


def clip_windows(segments, frames, vad, resume_at):
    last_end = 0
    segment = next(segments)
    for index, following in enumerate(chain(segments, [None])):
        next_start = following[0]["start"] if following else frames / RATE
        first = segment[0]["start"]
        last = max(word["end"] for word in segment)
        if vad:
            start = max(first - 0.65, (last_end + first) / 2)
            end = min(last + 0.65, (last + next_start) / 2)
        else:
            start = (last_end + first) / 2 if index else 0
            end = (last + next_start) / 2 if following else frames / RATE
        start_sample = max(0, round(start * RATE))
        end_sample = min(frames, round(end * RATE))
        if index >= resume_at and end_sample - start_sample >= RATE // 5:
            yield index, first, last, start_sample, end_sample, segment
        last_end = last
        segment = following


def clip_audio(audio, windows, detector, device, report, cancel):
    if detector is None:
        for window in windows:
            if cancel:
                cancel()
            yield window, None
        return
    import torch

    while batch := list(islice(windows, 40 if device == "cuda" else 20)):
        if cancel:
            cancel()
        samples = []
        for _, _, _, first, end, _ in batch:
            audio.seek(first)
            samples.append(audio.read(end - first, dtype="int16"))
        try:
            regions = list(vad_regions(samples, detector, device))
        except torch.cuda.OutOfMemoryError:
            if device != "cuda":
                raise
            device = "cpu"
            detector = detector.to(device)
            torch.cuda.empty_cache()
            report("Continuing the voice activity detector on CPU after a GPU memory limit")
            regions = list(vad_regions(samples, detector, device))
        for window, data, speech in zip(batch, samples, regions, strict=True):
            index, first, last, start_sample, end_sample, words = window
            if speech:
                start = max(0, min(speech[0][0], round((first - 0.19) * RATE) - start_sample))
                end = min(len(data), max(speech[-1][1], round((last + 0.28) * RATE) - start_sample))
                data = data[start:end]
                end_sample = start_sample + end
                start_sample += start
            yield (index, first, last, start_sample, end_sample, words), data


def prepare_clips(source, output, destination, source_id, language="auto", vad=True,
                  report=progress, cancel=None):
    import numpy as np
    import soundfile as sf

    settings = read_json(output / "asr.json")
    actual_language = language
    if language == "auto":
        opening = list(islice(group_words(read_words(output)), 40))
        if not opening:
            raise ValueError("The recognizer found no speech with valid timestamps.")
        actual_language = identify_language(opening)
    segments = group_words(read_words(output, actual_language))
    first_segment = next(segments, None)
    if not first_segment:
        raise ValueError("The recognizer found no speech with valid timestamps.")
    segments = chain([first_segment], segments)
    wav_dir = destination / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    detector = None
    vad_device = "cpu"
    if vad:
        import torch
        torch.set_num_threads(1)
        if settings["device"] == "cuda" and torch.cuda.is_available():
            vad_device = "cuda"
        # PyTorch's native Windows path loader cannot open every Unicode filename.
        with files("silero_vad.data").joinpath("silero_vad.jit").open("rb") as weights:
            detector = torch.jit.load(weights, map_location="cpu").eval().to(vad_device)
    clip_count, resume_at = clip_checkpoint(destination, {"asr": settings, "source_id": source_id,
                                          "language": actual_language, "vad": vad}, wav_dir)
    manifest_path = destination / "clips.jsonl"
    with sf.SoundFile(str(source)) as audio, manifest_path.with_suffix(".part").open(
            "a", encoding="utf-8") as manifest:
        windows = clip_windows(segments, settings["frames"], vad, resume_at)
        for window, samples in clip_audio(audio, windows, detector, vad_device, report, cancel):
            if cancel:
                cancel()
            index, _, _, start_sample, end_sample, words = window
            clip_id = f"{source_id}-{index + 1:07d}"
            wave_path = wav_dir / f"{clip_id}.wav"
            temporary = wave_path.with_suffix(".part")
            if samples is None:
                audio.seek(start_sample)
                if not copy_clip(audio, temporary, end_sample - start_sample, cancel):
                    temporary.unlink(missing_ok=True)
                    continue
            else:
                if not len(samples) or np.max(np.abs(samples.astype(np.int32))) < 32:
                    continue
                sf.write(str(temporary), samples, RATE, format="WAV", subtype="PCM_16")
            os.replace(temporary, wave_path)
            clip = normalize_clip({"id": clip_id, "source": source_id, "start_sample": start_sample,
                                   "end_sample": end_sample, "words": words}, actual_language)
            manifest.write(json.dumps(clip, ensure_ascii=False) + "\n")
            clip_count += 1
            if clip_count % 25 == 0:
                manifest.flush()
                report("Preparing training WAV files", end_sample, settings["frames"], clips=clip_count)
    if not clip_count:
        raise ValueError("No valid speech clips were produced.")
    os.replace(manifest_path.with_suffix(".part"), manifest_path)
    report("Speech clips saved", clip_count, clip_count, language=actual_language, vad=vad)
    return actual_language


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("work", type=Path, nargs="?")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device-cache", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--language", choices=["auto", *LANGUAGES], default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--source-id", default="recording")
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--proof-session", action="store_true")
    options = parser.parse_args()
    if not options.proof_session and (options.source is None or options.work is None):
        parser.error("Provide the source and work paths for transcription.")
    if options.batch is not None and options.batch < 1:
        parser.error("--batch must be a positive number.")
    if not options.proof_session:
        progress("Loading Pianissimo", percent=0)
    model = Pianissimo(options.model, options.device)
    if options.proof_session:
        for line in sys.stdin:
            path, reference = json.loads(line)
            try:
                reply = {"proof": check_speech(model, path, reference)}
            except (RuntimeError, ValueError, OSError) as exc:
                reply = {"proof_error": str(exc)}
            print(json.dumps(reply, ensure_ascii=True), flush=True)
        return
    if model.cuda_error:
        progress("Using Pianissimo on CPU after CUDA initialization failed", percent=0, detail=model.cuda_error)
    device = model.settings["device"]
    work = options.work / device if options.device_cache else options.work
    clips = options.clips / device if options.device_cache and options.clips else options.clips
    asr_report = report_range(progress, 0, 90 if clips else 100)
    transcribe(options.source, work, model, options.batch or model.batch_size(), options.limit, report=asr_report)
    del model
    if clips:
        clips_report = report_range(progress, 90, 100)
        clips_report("Preparing training WAV files")
        prepare_clips(options.source, work, clips, options.source_id, options.language,
                      not options.no_vad, report=clips_report)
        if options.device_cache:
            write_json(options.clips / "device.json", {"device": device})


if __name__ == "__main__":
    main()
