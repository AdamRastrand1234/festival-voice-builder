"""Package the local NVDA synth driver without work or recording data."""

from pathlib import Path
import zipfile

from .media import ROOT


def build(destination=None):
    if destination is None:
        destination = ROOT / "FestivalSpeechSynthesizer.nvda-addon"
    source = ROOT / "nvda"
    names = ("manifest.ini", "synthDrivers/festivalVoiceBuilder.py")
    temporary = Path(destination).with_suffix(".part")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(source / name, name)
        archive.write(ROOT / "LICENSE", "LICENSE.txt")
    temporary.replace(destination)
    return destination


if __name__ == "__main__":
    print(build())
