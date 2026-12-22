"""Klang Pianissimo inference and metadata for its pinned ONNX export."""

import os

MODEL_ID = "KlangAI/pianissimo-sv"
MODEL_EXPORT = "KlangAI/pianissimo-sv-onnx"
MODEL_REVISION = "63730c6021234f26b9bbae9a07a04fec39e7a52e"
MODEL_DIRECTORY = "pianissimo-sv"
MODEL_FILES = {
    "config.json": (116, "f19eee59d2ba995f6d5cdb164e30dd64d2a8b7ed0ce9f2198ab68a5467445694"),
    "vocab.txt": (93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    "decoder_joint-model.int8.onnx": (30025652, "0f9213242acd8874f2717c5e3cdb888d4e7673ddf3abb9ee3a2fd2eaf0acdd03"),
    "encoder-model.int8.onnx": (630313965, "13288a5f4f009bf6bf8a3260044d098f6922e8caf1c564521d4962fa5749f66c"),
}
ASR_RATE = 16000


def model_available(directory):
    try:
        return all((directory / name).is_file() and (directory / name).stat().st_size == size
                   for name, (size, _) in MODEL_FILES.items())
    except OSError:
        return False


class Pianissimo:
    settings = {"model": MODEL_ID, "model_revision": MODEL_REVISION, "device": "cpu", "precision": "int8"}

    def __init__(self, directory):
        if not model_available(directory):
            raise RuntimeError(f"Run install.bat to install {MODEL_ID}.")
        import onnx_asr
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 2) - 1))
        adapter = onnx_asr.load_model(path=directory, quantization="int8", sess_options=options,
                                     providers=["CPUExecutionProvider"])
        self.recognizer = adapter.with_timestamps()
        self.backend = adapter.asr
        self.punctuation = [index for index, token in self.backend._vocab.items()
                            if token.strip() in {",", ".", "?", "!", ":", ";", "/"}]
        self.digits = [index for index, token in self.backend._vocab.items()
                       if any(character.isdecimal() for character in token)]

    def decode(self, chunks, *, literal=False, spell_numbers=False):
        import numpy as np
        from scipy.signal import resample_poly

        arrays = [resample_poly(audio, 320, 441) for audio in chunks]
        # ONNX-ASR requires at least 100 ms of audio.
        minimum = ASR_RATE // 10
        arrays = [np.pad(audio, (0, max(0, minimum - len(audio)))) for audio in arrays]
        decode_step = self.backend._decode
        masked = self.punctuation if literal else []
        if spell_numbers:
            masked = [*masked, *self.digits]

        def decode_with_mask(*args):
            logits, duration, state = decode_step(*args)
            logits[masked] = -np.inf
            return logits, duration, state

        if masked:
            self.backend._decode = decode_with_mask
        try:
            return [
                (result.text, [{"token": token, "start": start, "end": end}
                               for token, start, end in zip(result.tokens, result.timestamps,
                                                            result.end_timestamps, strict=True)])
                for result in self.recognizer.recognize(arrays, sample_rate=ASR_RATE, batch_size=len(arrays))
            ]
        finally:
            if masked:
                del self.backend._decode
