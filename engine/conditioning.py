"""Pass the selected recording spans and their analysis context to the vocoder."""

from functools import lru_cache

import numpy as np


SOURCE_RATE = 22050
VOCODER_RATE = 24000
# The resampling ratio is 160/147. Align each span to the same output sample grid.
ALIGNMENT = 147
CONTEXT = 32


class Conditioning:
    def __init__(self, work, database, files):
        from hybrid import read_pcm

        self.recording = lru_cache(maxsize=24)(lambda index: read_pcm(work / "wav" / (files[index] + ".wav")))
        self.database = database
        self.blocks = []
        self.spans = []
        self.samples = 0
        self.packed = 0
        self.switches = 0

    def add_span(self, signal, first, last, voiced_join=False):
        length = last - first
        if length <= 0:
            return
        padding = CONTEXT + (self.samples - self.packed - CONTEXT) % ALIGNMENT
        block = np.zeros(padding + length + CONTEXT, dtype="<i2")
        if signal is not None:
            start, end = max(0, first - CONTEXT), min(len(signal), last + CONTEXT)
            offset = padding + start - first
            block[offset:offset + end - start] = (signal[start:end] * 32768).astype("<i2")
        self.blocks.append(block)
        self.spans.append((self.packed + padding, length, int(voiced_join)))
        self.samples += length
        self.packed += len(block)

    def add_selection(self, sequence, voiced):
        units = self.database["ranges"][sequence]
        phones = self.database["contexts"][sequence, 2]
        clip, first, last, _ = units[0]
        voiced_join = False
        for i, (next_clip, next_first, next_last, _) in enumerate(units[1:], 1):
            if next_clip == clip and abs(next_first - last) <= 2:
                last = next_last
                continue
            self.add_span(self.recording(clip), first, last, voiced_join)
            self.switches += 1
            voiced_join = voiced[i - 1] and voiced[i] and phones[i - 1] == phones[i]
            clip, first, last = next_clip, next_first, next_last
        self.add_span(self.recording(clip), first, last, voiced_join)

    def add_pause(self):
        self.add_span(None, 0, SOURCE_RATE // 12)

    def save(self, destination):
        if not self.spans:
            raise ValueError("Festival did not select any recorded speech.")
        stage = destination.with_suffix(".part")
        with stage.open("wb") as file:
            np.savez(file, pcm=np.concatenate(self.blocks), spans=np.asarray(self.spans, dtype="<i8"))
        stage.replace(destination)
        return {"source_switches": self.switches}
