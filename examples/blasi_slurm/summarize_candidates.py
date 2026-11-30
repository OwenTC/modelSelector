"""Summarize pending Blasi models from a fits.tsv checkpoint using AICc."""

import argparse
import csv
from itertools import combinations
import json
from math import comb, isfinite
from pathlib import Path
import sys

from modelSelector import AIC_c, ModelSelectionResult
from modelSelector.selection_aglorithm.utils import _get_n_parameters_to_delete


DEFAULT_MEASUREMENTS = Path(__file__).resolve().parent / "inputs/petab/measurements.tsv"
BASAL_RATE = "a_b"
BULK_THRESHOLD = 65_536


def read_checkpoint(path):
    """Read completed fits and recover the supermodel's mask and motif order."""
    scores = ModelSelectionResult()
    supermodel_id = ""
    with path.open(encoding="utf-8") as stream:
        if stream.readline().rstrip("\n").split("\t") != ["model_id", "obj", "log10_parameters"]:
            raise ValueError("Expected the Blasi fits.tsv header.")
        for number, line in enumerate(stream, start=2):
            if not line.endswith("\n"):
                print(f"Ignoring an unfinished checkpoint record on line {number}.", file=sys.stderr)
                break
            model_id, value, parameters = line.rstrip("\n").split("\t")
            bits = model_id[2:]
            score = float(value)
            if (not model_id.startswith("M_") or not bits or set(bits) - {"0", "1"}
                    or (scores and len(bits) != scores.n_parameters)
                    or not isfinite(score) or model_id in scores):
                raise ValueError(f"Invalid checkpoint record for {model_id} on line {number}.")
            scores[model_id] = score
            if not supermodel_id or bits.count("1") > supermodel_id.count("1"):
                supermodel_id = model_id
                supermodel_parameters = parameters

    if not scores:
        raise ValueError("The checkpoint contains no completed fits.")
    full_mask = int(supermodel_id[2:], 2)
    if any(int(model_id[2:], 2) & ~full_mask for model_id in scores):
        raise ValueError("The checkpoint must include a fitted supermodel containing every recorded model.")
    parameters = json.loads(supermodel_parameters)
    if (not isinstance(parameters, dict) or len(parameters) != full_mask.bit_count() + 1
            or BASAL_RATE not in parameters):
        raise ValueError("Expected the supermodel's named motif multipliers and basal rate.")
    # The Blasi checkpoint writes parameter names in model-ID bit order.
    return scores, supermodel_id, tuple(name for name in parameters if name != BASAL_RATE)


def observation_count(checkpoint, override):
    """Use saved run settings when available and the bundled Blasi data otherwise."""
    if override is not None:
        return override, "--n-data"
    settings = checkpoint.with_name("settings.json")
    if settings.exists():
        return json.loads(settings.read_text())["n_data"], str(settings)
    with DEFAULT_MEASUREMENTS.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        return sum(isfinite(float(row["measurement"])) for row in rows), "bundled Blasi measurements"


def count_level(bits, size, fitted, witnesses):
    """Count pending masks and their motif occurrences at one size."""
    full_mask = sum(bits)
    bulk = []
    individual = []
    for witness in witnesses:
        if comb(witness.bit_count(), size) > BULK_THRESHOLD:
            bulk.append(witness)
        else:
            individual.append(witness)

    pending = 0
    occurrences = dict.fromkeys(bits, 0)

    def add_uncovered(selected, free, needed, possible_witnesses):
        nonlocal pending
        available = free.bit_count()
        if needed > available:
            return
        possible_witnesses = [mask for mask in possible_witnesses
                              if (mask & free).bit_count() >= needed]
        if not possible_witnesses:
            ways = comb(available, needed)
            pending += ways
            with_motif = comb(available - 1, needed - 1) if needed else 0
            for bit in bits:
                if selected & bit:
                    occurrences[bit] += ways
                elif free & bit:
                    occurrences[bit] += with_motif
            return
        if needed == 0:
            return

        # Every completion must pick a bit outside each remaining witness.
        # Partition by the first such bit for the most restrictive witness.
        witness = max(possible_witnesses, key=lambda mask: (mask & free).bit_count())
        outside = free & ~witness
        while outside:
            bit = outside & -outside
            outside ^= bit
            free ^= bit
            add_uncovered(selected | bit, free, needed - 1,
                          [mask for mask in possible_witnesses if mask & bit])

    add_uncovered(0, full_mask, size, bulk)

    unavailable = fitted.copy()
    for witness in individual:
        if not any(witness & mask == witness for mask in bulk):
            active = (bit for bit in bits if witness & bit)
            unavailable.update(map(sum, combinations(active, size)))
    for mask in unavailable:
        if any(mask & witness == mask for witness in bulk):
            continue
        pending -= 1
        while mask:
            bit = mask & -mask
            occurrences[bit] -= 1
            mask ^= bit

    return pending, tuple(occurrences.values())


def summarize(scores, supermodel_id, n_data, best_score):
    """Replay ModelSelector's AICc bounds against the best saved fit."""
    width = len(supermodel_id) - 2
    bits = tuple(1 << (width - 1 - index)
                 for index, selected in enumerate(supermodel_id[2:]) if selected == "1")
    n_motifs = len(bits)
    if type(n_data) is not int or n_data <= n_motifs + 2:
        raise ValueError("AICc requires more observations than the number of fitted parameters plus one.")

    criterion = AIC_c()
    fitted = [set() for _ in range(n_motifs + 1)]
    witnesses = [[] for _ in fitted]
    max_size = n_motifs
    for model_id, score in scores.items():
        mask = int(model_id[2:], 2)
        size = mask.bit_count()
        fitted[size].add(mask)
        if size < 2:
            continue
        # AICc counts the basal rate in addition to the selected motif multipliers.
        depth = _get_n_parameters_to_delete(best_score, score, size + 1, n_data, criterion)
        if model_id == supermodel_id:
            if depth > 0:
                max_size = max(0, size - depth - 1)
            continue
        # Match the search's protection of the basal-only model (size zero).
        for child_size in range(max(1, size - depth), size):
            witnesses[child_size].append(mask)

    for size, fitted_masks in enumerate(fitted):
        total = comb(n_motifs, size)
        pending, occurrences = (count_level(bits, size, fitted_masks, witnesses[size])
                                if size <= max_size else (0, (0,) * n_motifs))
        yield len(fitted_masks), total - len(fitted_masks) - pending, pending, occurrences


def main():
    """Print fitted, excluded, and pending counts and pending motif frequencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path, help="Path to the Blasi fits.tsv checkpoint")
    parser.add_argument("--n-data", type=int, help="Override the number of observations used for AICc")
    args = parser.parse_args()
    try:
        scores, supermodel_id, names = read_checkpoint(args.fits)
        n_data, source = observation_count(args.fits, args.n_data)
        best_id, best_score = scores.get_best_model()
        levels = list(summarize(scores, supermodel_id, n_data, best_score))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(f"Best fitted AICc {best_score:.8f} ({best_id})")
    print(f"Observations {n_data} ({source})")
    print(f"Model sizes count motif multipliers. Every model also fits {BASAL_RATE}.")
    print(f"{'Size':>4} {'Fitted':>12} {'Excluded':>12} {'Pending':>12}")
    for size, (fitted, excluded, pending, _) in enumerate(levels):
        print(f"{size:4} {fitted:12,} {excluded:12,} {pending:12,}")
    totals = [sum(level[column] for level in levels) for column in range(3)]
    print(f"{'All':>4} {totals[0]:12,} {totals[1]:12,} {totals[2]:12,}")

    for size, (_, _, pending, occurrences) in enumerate(levels):
        if pending == 0:
            continue
        if size == 0:
            print(f"\nSize 0 includes only {BASAL_RATE}.")
            continue
        print(f"\nMotif inclusion among {pending:,} pending models of size {size}")
        ranked = sorted(zip(names, occurrences), key=lambda entry: (-entry[1], entry[0]))
        for name, count in ranked:
            print(f"  {name:25} {count:12,} {count / pending:7.2%}")


if __name__ == "__main__":
    main()
