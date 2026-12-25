"""Klang Pianissimo inference and metadata for its pinned ONNX export."""

import os
from pathlib import Path
import sys

MODEL_ID = "KlangAI/pianissimo-sv"
MODEL_EXPORT = "KlangAI/pianissimo-sv-onnx"
MODEL_REVISION = "63730c6021234f26b9bbae9a07a04fec39e7a52e"
MODEL_DIRECTORY = "pianissimo-sv"
MODEL_SHARED_FILES = {
    "config.json": (116, "f19eee59d2ba995f6d5cdb164e30dd64d2a8b7ed0ce9f2198ab68a5467445694"),
    "vocab.txt": (93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
}
MODEL_FILES = {
    **MODEL_SHARED_FILES,
    "decoder_joint-model.int8.onnx": (30025652, "0f9213242acd8874f2717c5e3cdb888d4e7673ddf3abb9ee3a2fd2eaf0acdd03"),
    "encoder-model.int8.onnx": (630313965, "13288a5f4f009bf6bf8a3260044d098f6922e8caf1c564521d4962fa5749f66c"),
}
CUDA_MODEL_FILES = {
    **MODEL_SHARED_FILES,
    "decoder_joint-model.fp16.onnx": (36267462, "a3df1639600cfee598f3a003f4bdee0f76170d0f104effb88885236749b0c4aa"),
    "encoder-model.fp16.onnx": (1246604787, "1e7c36488dc3946eb2f0ea487135beaf1408b6f1967bad1be56908a7f12c3466"),
}
CUDA_PACKAGES = Path(__file__).resolve().parents[1] / ".runtime" / "onnx-cuda"
CUDA_PROVIDER = "CUDAExecutionProvider"
DEVICE_CHOICES = ("auto", "cpu", "cuda")
ASR_RUNTIME_VERSION = 2
ASR_RATE = 16000


def model_available(directory, files=MODEL_FILES):
    try:
        return all((directory / name).is_file() and (directory / name).stat().st_size == size
                   for name, (size, _) in files.items())
    except OSError:
        return False


class Pianissimo:
    def __init__(self, directory, device="auto"):
        self.cuda_error = None
        adapter = None
        if device != "cpu" and cuda_installed(directory):
            try:
                adapter = self._load_cuda(directory)
            except Exception as error:
                if device == "cuda":
                    raise RuntimeError(f"Pianissimo could not start CUDA: {error}") from error
                self.cuda_error = str(error)
        elif device == "cuda":
            raise RuntimeError("Run install.bat to install Pianissimo CUDA on a supported NVIDIA GPU.")
        if adapter is None:
            if not model_available(directory):
                raise RuntimeError(f"Run install.bat to install {MODEL_ID}.")
            adapter = self._load(directory, "int8", ["CPUExecutionProvider"])
            actual, precision = "cpu", "int8"
        else:
            actual, precision = "cuda", "fp16"
        self.settings = {"model": MODEL_ID, "model_revision": MODEL_REVISION,
                         "device": actual, "precision": precision}
        self.recognizer = adapter.with_timestamps()
        self.backend = adapter.asr
        self.punctuation = [index for index, token in self.backend._vocab.items()
                            if token.strip() in {",", ".", "?", "!", ":", ";", "/"}]
        self.digits = [index for index, token in self.backend._vocab.items()
                       if any(character.isdecimal() for character in token)]

    @staticmethod
    def _load(directory, precision, providers):
        import onnx_asr
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = os.cpu_count() or 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return onnx_asr.load_model(path=directory, quantization=precision,
                                   sess_options=options, providers=providers)

    def _load_cuda(self, directory):
        # PyTorch provides the matching CUDA and cuDNN DLLs. Keep the two
        # ONNX Runtime packages in separate directories since they share a module name.
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch could not access an NVIDIA GPU.")
        if str(CUDA_PACKAGES) not in sys.path:
            sys.path.insert(0, str(CUDA_PACKAGES))
        adapter = self._load(directory, "fp16", [
            (CUDA_PROVIDER, {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"])
        for session in (adapter.asr._encoder, adapter.asr._decoder_joint):
            if CUDA_PROVIDER not in session.get_providers():
                raise RuntimeError("ONNX Runtime did not initialize its CUDA provider.")
            session.disable_fallback()
        return adapter

    def batch_size(self):
        if self.settings["device"] == "cpu":
            return 1
        import torch

        free_bytes, _ = torch.cuda.mem_get_info()
        return max(1, min(8, (free_bytes - 512 * 1024**2) // (768 * 1024**2)))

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


def cuda_installed(directory):
    """Check the optional model and runtime without importing GPU libraries in the web server."""
    provider = "onnxruntime_providers_cuda.dll" if os.name == "nt" else "libonnxruntime_providers_cuda.so"
    return (CUDA_PACKAGES / "onnxruntime" / "capi" / provider).is_file() and model_available(directory, CUDA_MODEL_FILES)
