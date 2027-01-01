"""Enumerate the recorded candidates that Festival can search."""

from functools import lru_cache
import json


def catalogue_rows(path):
    """Keep row order, including FestVox's 0_0 placeholders for ignored segments."""
    with path.open(encoding="ascii") as file:
        for line in file:
            if line.strip() == "EST_Header_End":
                break
        for line in file:
            name, clip, first, center, last = line.split()
            yield name, clip, float(first), float(center), float(last)


def unit_index(work, aligned, method, destination):
    from voice import PREFIX, load_json, read_labels

    source = load_json(aligned / "source.json")
    translations = {symbol: ipa for ipa, symbol in source["inventory"].items()}

    @lru_cache(maxsize=32)
    def segments(clip):
        return read_labels(aligned / "lab" / (clip + ".lab"))

    def clunits():
        catalogue = work / "festival/clunits" / (PREFIX + ".catalogue")
        for name, clip, first, center, last in catalogue_rows(catalogue):
            if name == "0_0" or last <= first:
                continue
            label = name.rsplit("_", 1)[0]
            labs = segments(clip)
            # Legacy Festival catalogues can retain a predicted final
            # pause after the last recorded label. It has no audio.
            if label == "pau" and labs and first >= labs[-1][2] - 1e-5:
                continue
            context = []
            for i, (_, start, end) in enumerate(labs):
                if start <= center < end:
                    context = [translations.get(phone, phone) for phone, _, _ in labs[max(0, i - 1):i + 2]]
                    break
            yield {"id": name, "clip": clip, "label": translations.get(label, label),
                   "context": context, "first": first, "last": last}

    def multisyn():
        from multisyn import diphones

        for clip, left, right, first, last in diphones(work):
            label = [translations.get(phone, phone) for phone in (left, right)]
            yield {"id": left + "_" + right, "clip": clip, "label": "–".join(label),
                   "context": label, "first": first, "last": last}

    if method == "hybrid":
        from hybrid import export_candidates
        candidates = export_candidates(work, translations)
    else:
        candidates = clunits() if method == "clunits" else multisyn()
    staging = destination.with_suffix(".part")
    count = 0
    with staging.open("w", encoding="utf-8") as file:
        for unit in candidates:
            if unit["last"] <= unit["first"]:
                raise ValueError(f"Invalid native unit boundary for {unit['id']} in {unit['clip']}.")
            count += 1
            file.write(json.dumps({"index": count, **unit}, ensure_ascii=False) + "\n")
    if not count:
        raise ValueError("The variant has no recorded candidates to export.")
    staging.replace(destination)
    return count
