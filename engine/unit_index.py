"""Enumerate the recorded candidates that Festival can search."""

from functools import lru_cache
import json


def unit_index(work, aligned, method, destination):
    from voice import PREFIX, load_json, read_labels

    source = load_json(aligned / "source.json")
    translations = {symbol: ipa for ipa, symbol in source["inventory"].items()}

    @lru_cache(maxsize=32)
    def segments(clip):
        return read_labels(aligned / "lab" / (clip + ".lab"))

    def clunits():
        catalogue = work / "festival/clunits" / (PREFIX + ".catalogue")
        with catalogue.open(encoding="ascii") as file:
            for line in file:
                if line.strip() == "EST_Header_End":
                    break
            for line in file:
                name, clip, first, center, last = line.split()
                label = name.split("_", 1)[0]
                when = float(center)
                labs = segments(clip)
                # Legacy Festival catalogues can retain a predicted final
                # pause after the last recorded label. It has no audio.
                if label == "pau" and labs and float(first) >= labs[-1][2] - 1e-5:
                    continue
                context = []
                for i, (_, start, end) in enumerate(labs):
                    if start <= when < end:
                        context = [translations.get(phone, phone) for phone, _, _ in labs[max(0, i - 1):i + 2]]
                        break
                yield {"id": name, "clip": clip, "label": translations.get(label, label),
                       "context": context, "first": float(first), "last": float(last)}

    def multisyn():
        for clip in source["files"]:
            labs = segments(clip)
            for left, right in zip(labs, labs[1:]):
                label = [translations.get(item[0], item[0]) for item in (left, right)]
                yield {"id": left[0] + "_" + right[0], "clip": clip, "label": "–".join(label),
                       "context": label, "first": (left[1] + left[2]) / 2,
                       "last": (right[1] + right[2]) / 2}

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
