"""CART-guided Viterbi selection over the full Festival CLUNITS catalogue."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from hybrid_selection import RATE, join_vectors, transitions, word_positions
from linguistics import scheme_string
from unit_analysis import index_recordings
from unit_index import catalogue_rows


def build_index(work, aligned):
    from voice import checkpoint, load_json

    checkpoint(work, "Indexing the full CLUNITS catalogue",
               lambda: index_recordings(work, aligned, load_json(aligned / "source.json"), "clunits"))


def catalogue_ids(catalogue, files, symbols, ranges, phones):
    """Match Festival's per-phone occurrence IDs to the aligned rows in time order."""
    result = np.full(len(phones), -1, np.int32)
    rows = catalogue_rows(catalogue)
    for i, (name, clip, start, _, end) in zip(range(len(phones)), rows, strict=True):
        if files[ranges[i, 0]] != clip:
            raise ValueError("The CLUNITS catalogue and its recordings are out of order. Rebuild this variant.")
        # Older trees can include a predicted final pause beyond the WAV.
        # The measured range ends at the actual last sample in that case.
        if name == "0_0" or end <= start or round(start * RATE) >= ranges[i, 2]:
            continue
        label, number = name.rsplit("_", 1)
        if symbols[phones[i]] != label:
            raise ValueError("The CLUNITS catalogue and its phone labels disagree. Rebuild this variant.")
        result[i] = int(number)
    return result


def load_clunits(work):
    from voice import PREFIX, load_json

    # Older voices have the full catalogue, even if some leaves were pruned.
    # Measure their recordings once, without refitting their CARTs.
    if not (work / "clunits.json").exists():
        build_index(work, (work / "lab").resolve().parent)
    info = load_json(work / "clunits.json")
    with np.load(work / "recorded-units.npz") as archive:
        data = dict(archive)
    contexts = data["contexts"][::2]
    phones = contexts[:, 2]
    halves = data["ranges"]
    ranges = halves[::2].copy()
    ranges[:, 2] = halves[1::2, 2]
    ids = catalogue_ids(work / "festival/clunits" / (PREFIX + ".catalogue"),
                        info["files"], info["symbols"], ranges, phones)
    groups, occurrences = {}, {}
    duration = np.log((ranges[:, 2] - ranges[:, 1]) / RATE)
    typical = np.zeros(len(info["symbols"]))
    for code, label in enumerate(info["symbols"]):
        group = np.flatnonzero((phones == code) & (ids >= 0))
        if len(group):
            groups[label] = group
            occurrences[label] = {int(ids[row]): i for i, row in enumerate(group)}
            typical[code] = np.median(duration[group])
    delta = duration - typical[phones]
    duration_cost = 0.9 * np.maximum(0, -delta - 0.27)**2 + 0.12 * delta**2
    pauses = phones == 0
    duration_cost[pauses] = np.maximum(0, (np.exp(duration[pauses]) - 0.18) * 6)**2

    # Compare both sides as one observation for each whole phone. Missing
    # pitch marks should contribute a neutral pitch, not an extreme period.
    features = data["features"]
    pitched = features[:, 1] > 0
    if pitched.any():
        features[~pitched, 1] = np.median(features[pitched, 1])
    features = features.reshape(len(phones), -1)
    features -= features.mean(axis=0)
    features /= np.maximum(features.std(axis=0), 0.12)

    # Festival can couple two instances of the same sound inside the phone.
    # Estimate that seam at the pitch mark nearest its centre. Otherwise the
    # actual join will be at the boundary between two different sounds.
    joins = join_vectors(data["joins"], halves[:, 3], data["edges"], pitch_weight=5.1)
    middle = joins[::2, 1]
    boundary = np.stack((joins[::2, 0], joins[1::2, 1]), axis=1)
    internal = np.stack((np.roll(middle, 1, axis=0), middle), axis=1)
    contiguous = np.r_[False, (ranges[1:, 0] == ranges[:-1, 0]) & (ranges[1:, 1] == ranges[:-1, 2])]
    words = data["words"][::2]
    return dict(groups=groups, occurrences=occurrences, ids=ids, contexts=contexts,
                symbols={label: i for i, label in enumerate(info["symbols"])},
                distances=data["phone_distances"], flags=data["flags"][::2, 1:],
                vocabulary=info["vocabulary"], words=words, positions=word_positions(words, ranges[:, 0])[::2],
                word_cost=0.2 + np.log1p(np.bincount(words)) / 35, features=features,
                duration_cost=duration_cost, contiguous=contiguous,
                boundary={"ranges": ranges, "join": boundary}, internal={"ranges": ranges, "join": internal})


def target_cost(db, current, context, flags, word, position, leaf, residual):
    """Treat the predicted cluster as a preference, never an eligibility test."""
    mismatch = db["distances"][db["contexts"][current], context]
    cost = 0.6 * (mismatch @ np.array([0.18, 0.75, 0., 0.75, 0.18]))
    cost += 0.09 * np.sum(db["flags"][current] != flags, axis=1)
    cost += db["duration_cost"][current]
    if context[2] != 0:
        recorded = db["words"][current]
        cost += 0.6 * ((recorded != word) * db["word_cost"][recorded]
                       + 0.24 * np.sum(db["positions"][current] != position, axis=1))
    if len(leaf):
        # The CART stores each member's distance and the cluster's mean
        # distance. Score the other recordings against its acoustic centroid.
        centroid = db["features"][current[leaf]].mean(axis=0)
        cost += np.mean((db["features"][current] - centroid)**2, axis=1)
        cost[leaf] += 0.2 * np.minimum(residual**2, 9.) - 2.
    return cost


def join_cost(db, previous, current, costs, context):
    """Search all predecessors, allowing Festival to couple inside a shared phone."""
    matched = db["contiguous"][current] & (db["contexts"][current, 1] == context[1])
    best = np.empty(len(current))
    source = np.empty(len(current), np.int32)
    for mask, edge, penalty in ((matched, "internal", 2.3), (~matched, "boundary", 4.3)):
        if mask.any():
            if context[1] == 0 or context[2] == 0:
                penalty *= 0.68
            best[mask], source[mask] = transitions(db[edge], previous, current[mask], costs, penalty)
    return best, source


def select_clunits(db, rows, stats):
    """Select one full catalogue occurrence per segment, including silence."""
    labels = [row[0] for row in rows]
    codes = [0, 0, *[db["symbols"][label] for label in labels], 0, 0]
    positions = word_positions(np.array([row[4] for row in rows]))[::2]
    history = []
    for i, row in enumerate(rows):
        label, stress, prev, following, word = row[:5]
        current = db["groups"].get(label)
        if current is None:
            raise ValueError(f"No recorded CLUNITS instances for {label}. Rebuild this voice.")
        context = np.array(codes[i:i + 5])
        flags = np.array([stress in {"1", "2"}, prev == "0", following == "0"])
        lookup = db["occurrences"][label]
        members = [(lookup[int(k)], float(v)) for k, v in zip(row[6::2], row[7::2], strict=True)
                   if int(k) in lookup]
        leaf = np.array([index for index, _ in members], dtype=np.intp)
        residual = np.array([value for _, value in members]) - (float(row[5]) if members else 0.)
        local = target_cost(db, current, context, flags, db["vocabulary"].get(word, -1),
                            positions[i], leaf, residual)
        source = None
        if history:
            best, source = join_cost(db, history[-1][0], current, costs, context)
            local += best
        costs = local - local.min()
        history.append((current, source, leaf))
        stats["max_candidates"] = max(stats["max_candidates"], len(current))
    if not history:
        raise ValueError("No CLUNITS targets were generated.")
    chosen = []
    index = costs.argmin()
    for current, source, leaf in reversed(history):
        chosen.append(int(db["ids"][current[index]]))
        if index not in leaf:
            stats["outside_cluster"] += 1
        if source is not None:
            index = source[index]
    return chosen[::-1]


def settings():
    # The Viterbi pass already included all continuations. The native hook
    # hands its winning IDs to Festival for optimal coupling and waveform joins.
    return ["""(set! clunits_params (cons '(extend_selections 0) clunits_params))
(define (fvb-winner item)
  (let ((id (car fvb_choices)))
    (set! fvb_choices (cdr fvb_choices))
    (list (list (list id 0)) 0)))
(set! clunits_cand_hooks (list fvb-winner))
(define (fvb-clunits-write utt ids path)
  (set! fvb_choices ids)
  (Clunits_Select utt)
  (if fvb_choices (error "Unmatched CLUNITS choices"))
  (Clunits_Get_Units utt)
  (Clunits_Join_Units utt)
  (utt.save.wave utt path 'riff))
(define (fvb-clunits-query utt path use-pause)
  (let ((out (fopen path "w")))
    (mapcar
      (lambda (item)
        (let ((tree (assoc_string (item.name item) clunits_selection_trees)))
          (if (and (not use-pause) (string-equal (item.name item) "pau"))
              (item.delete item)
              (begin
                (format out "%s\\t%s\\t%s\\t%s\\t%s" (item.name item)
                  (item.feat item "R:SylStructure.parent.stress")
                  (item.feat item "R:SylStructure.p.name")
                  (item.feat item "R:SylStructure.n.name")
                  (item.feat item "R:SylStructure.parent.parent.name"))
                (if tree
                    (let ((leaf (wagon item (cadr tree))))
                      (format out "\\t%f" (cadr leaf))
                      (mapcar (lambda (entry) (format out "\\t%d\\t%f" (car entry) (cadr entry)))
                              (car leaf))))
                (format out "\\n")))))
      (utt.relation.items utt 'Segment))
    (fclose out)
    (utt.save utt (string-append path ".utt"))))""",
            "(Parameter.set 'Synth_Method 'None)"]


def render(db, phrases, run):
    """Use the same Festival front end and selected path in batch and warm sessions."""
    prompts = []
    pauses = "t" if "pau" in db["groups"] else "nil"
    for text, entries, path in phrases:
        prompts.extend(entries.values())
        prompts.append(f'(fvb-clunits-query (utt.synth (Utterance Text {scheme_string(text)})) '
                       f'"{path}.tsv" {pauses})')
    run(prompts)
    stats = {"max_candidates": 0, "outside_cluster": 0}
    forms = []
    with threadpool_limits(limits=1, user_api="blas"):
        for _, _, path in phrases:
            with Path(f"{path}.tsv").open(encoding="ascii") as file:
                rows = [line.rstrip().split("\t") for line in file]
            selected = select_clunits(db, rows, stats)
            ids = " ".join(map(str, selected))
            forms.append(f'(fvb-clunits-write (utt.load nil "{path}.tsv.utt") \'({ids}) "{path}")')
    run(forms)
    return stats
