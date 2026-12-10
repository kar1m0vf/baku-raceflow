"""Evaluate all eight factorial cells and replicate-level signed contrasts."""

from itertools import combinations, product

import numpy as np

from lab10.common import Candidate, estimate, evaluate, parser, planned_seeds, warmup_from, write_json


PRACTICAL_MIN = 1.0
LEVELS = tuple(product((-1, 1), repeat=3))
DESIGN = tuple(Candidate(3 + (a == 1), 3 + (b == 1), "B" if c == 1 else "A") for a, b, c in LEVELS)
FACTORS = "ABC"


def run(outdir, jobs, runs=None):
    seeds = planned_seeds(outdir)
    if runs is None:
        runs = evaluate(DESIGN, seeds, warmup_from(outdir), jobs)
    sample = []
    for candidate in DESIGN:
        records = runs[candidate.name]
        if tuple(r["seed"] for r in records) != seeds:
            raise ValueError(f"Reordered or unpaired seeds for {candidate.name}")
        sample.append([r["p95"] for r in records])
    response = np.array(sample)
    levels = np.array(LEVELS)
    cells = [{"config": candidate.name, "levels": level, **estimate(y)}
             for candidate, level, y in zip(DESIGN, LEVELS, response, strict=True)]
    effects = []
    for size in range(1, 4):
        for subset in combinations(range(3), size):
            label = "".join(FACTORS[i] for i in subset)
            signs = np.prod(levels[:, subset], axis=1)
            ci = estimate(signs @ response / 4)
            effects.append({"term": label, **ci, "detectable": ci["lower"] > 0 or ci["upper"] < 0,
                            "practical": ci["lower"] > PRACTICAL_MIN or ci["upper"] < -PRACTICAL_MIN})

    # Display the effect of changing the signs within each Sahil capacity,
    # averaging over the two Icherisheher levels inside every seed block.
    ac = []
    for a in (-1, 1):
        low = response[(levels[:, 0] == a) & (levels[:, 2] == -1)].mean(axis=0)
        high = response[(levels[:, 0] == a) & (levels[:, 2] == 1)].mean(axis=0)
        ac.append({"sahil": 3 + (a == 1), "nearest": estimate(low), "signs": estimate(high),
                   "difference": estimate(high - low)})

    result = {"seeds": list(seeds), "practical_min": PRACTICAL_MIN, "cells": cells,
              "effects": effects, "interaction_ac": ac}
    write_json(outdir / "factorial.json", result)
    print("Factorial effects (min): " + ", ".join(f"{row['term']}={row['mean']:+.3f}" for row in effects), flush=True)
    return result


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    run(args.outdir, args.jobs)
