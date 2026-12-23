"""Send the native ClusterGen parameter track to WORLD instead of MLSA."""

from pathlib import Path
import tempfile
import time

from hts_voice import track
from linguistics import Pronouncer, encode, scheme_string
from voice import RATE, chunks, tool, voice_settings
from world_vocoder import render_mel_cepstrum, write_wave


def cluster_frontend(work, method, profile):
    return [*voice_settings(work, method, profile), "(define (fvb-parameters-only utt) utt)",
            "(set! cluster_synth_method fvb-parameters-only)"]


def render_track(path):
    parameters = track(path)
    return render_mel_cepstrum(parameters[:, 2], parameters[:, 3:], 5.0)


def speak_cluster(work, method, profile, text, destination, language, inventory, *, frontend=None, lookup=None):
    began = time.monotonic()
    lookup = lookup or Pronouncer(language)
    with tempfile.TemporaryDirectory(prefix="cluster-world-", dir=work) as temporary:
        temporary = Path(temporary)
        forms = [] if frontend else cluster_frontend(work, method, profile)
        tracks = []
        for phrase in chunks(text):
            encoded, entries, _ = encode(phrase, lookup, inventory)
            if entries:
                path = temporary / f"{len(tracks):05d}.est"
                tracks.append(path)
                forms.extend(entries.values())
                forms.append(f'(track.save (utt.feat (utt.synth (Utterance Text {scheme_string(encoded)})) '
                             f'"param_track") {scheme_string(str(path))} "est_binary")')
        if not tracks:
            raise ValueError("Enter text with at least one pronounceable word.")
        if frontend:
            frontend(forms, timeout=9)
        else:
            scheme = temporary / "text.scm"
            scheme.write_text("\n".join(forms) + "\n", encoding="ascii")
            tool(work, f"prepare-{temporary.name}", "festival", "--heap", "14000000", "-b", scheme)
        metrics = write_wave(destination, (render_track(path) for path in tracks), pause=RATE // 12,
                             minimum_frames=RATE // 100 if frontend else RATE // 4)
    return {**metrics, "elapsed": round(time.monotonic() - began, 3), "sentences": len(tracks)}
