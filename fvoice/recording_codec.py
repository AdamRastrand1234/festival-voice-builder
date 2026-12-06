"""Reconstruct waveform detail with the DAC audio codec."""

import argparse
from functools import lru_cache

from .media import RUNTIME
from .vocoder import DOWN, UP


MODEL = "descript/dac_24khz"
REVISION = "6ba020b5ba7d9d8076fb90db7e67f27e31980f6e"
DIRECTORY = RUNTIME / "dac-24khz"
FILES = {
    "config.json": (542, "3af86549c509e5491367dab3f7093014bd559f441ba31fa7427b5f94232368d7"),
    "model.safetensors": (298652268, "7452e3fc6972991da871ae1a1c9d3e8e219aa247cc0f757018867d6a7fe59aaf"),
}
HOP = 320
BLOCK = 256
CONTEXT = 26


def install():
    from .install_model import download, sha256

    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, (size, checksum) in FILES.items():
        file = DIRECTORY / name
        if file.is_file() and file.stat().st_size == size and sha256(file) == checksum:
            continue
        stage = file.with_suffix(file.suffix + ".pending")
        try:
            download(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true", stage, size)
            if sha256(stage) != checksum:
                raise RuntimeError(f"The DAC file {name} failed SHA-256 verification. Run install.bat again.")
            stage.replace(file)
        finally:
            stage.unlink(missing_ok=True)
            stage.with_suffix(stage.suffix + ".part").unlink(missing_ok=True)


class RecordingCodec:
    def __init__(self, path=DIRECTORY, device=None):
        import torch
        from transformers import DacModel

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu" and torch.get_num_threads() > 4:
            torch.set_num_threads(4)
        self.model = DacModel.from_pretrained(path, local_files_only=True).eval().to(self.device)

    def encode(self, samples):
        import torch

        tensor = torch.as_tensor(samples, dtype=torch.float32, device=self.device)
        return self.model.encode(tensor[:, None], return_dict=True).quantized_representation

    def decode(self, features):
        from torch.nn import functional as F

        decoded = self.model.decode(quantized_representation=features, return_dict=True).audio_values
        # The odd-stride decoder loses eight samples at its last edge.
        missing = features.shape[-1] * HOP - decoded.shape[-1]
        return F.pad(decoded, (0, missing), mode="replicate")

    def render(self, guide):
        import numpy as np
        from scipy.signal import resample_poly
        import torch

        native = resample_poly(guide, UP, DOWN)
        size = len(native)
        count = (size + HOP - 1) // HOP
        native = np.pad(native, (0, count * HOP - size))
        repaired = []
        with torch.inference_mode():
            for start in range(0, count, BLOCK):
                end = min(start + BLOCK, count)
                left, right = max(0, start - CONTEXT), min(end + CONTEXT, count)
                latent = self.encode(native[None, left * HOP:right * HOP])
                waveform = self.decode(latent)[0, (start - left) * HOP:(end - left) * HOP]
                repaired.append(waveform.cpu().numpy())
        decoded = np.concatenate(repaired)[:size]
        return resample_poly(decoded, DOWN, UP)[:len(guide)]


@lru_cache(maxsize=1)
def recording_codec():
    return RecordingCodec()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", required=True)
    parser.parse_args()
    install()
