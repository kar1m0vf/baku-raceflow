"""Generate bounded numeric summaries and labels for an offline teaching experiment."""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np

from fis import DOMAINS, FEATURES


DATA_SEED = 92026
SPLIT_SEED = 94026
PATH = Path(__file__).with_name("data") / "synthetic_flows.csv.gz"
COLUMNS = ("flow_id", *FEATURES, "behavior", "is_scan", "split")

# Each component is weight, feature means, feature standard deviations.
# Counts match the handout, while the distributions are hypothetical and overlap.
POPULATIONS = {
    "bulk": (1379, 0, [(1, (133, 1210, .12), (33, 195, .10))]),
    "interactive": (1695, 0, [(1, (32, 200, .13), (20, 155, .13))]),
    "streaming": (978, 0, [(1, (60, 1080, .16), (23, 230, .12))]),
    "p2p": (1114, 0, [(.65, (78, 790, .76), (27, 180, .16)),
                     (.25, (54, 470, .69), (25, 170, .19)),
                     (.10, (38, 120, .60), (23, 70, .21))]),
    "fast_scan": (602, 1, [(1, (108, 95, .72), (35, 51, .16))]),
    "slow_scan": (232, 1, [(1, (9, 83, .68), (7, 43, .16))]),
}


def truncated_normal(rng, n, mean, sd, bounds):
    out = rng.normal(mean, sd, n)
    lo, hi = bounds
    invalid = (out < lo) | (out > hi)
    while np.any(invalid):
        out[invalid] = rng.normal(mean, sd, int(invalid.sum()))
        invalid = (out < lo) | (out > hi)
    return out


def generate_rows():
    rng = np.random.default_rng(DATA_SEED)
    split_rng = np.random.default_rng(SPLIT_SEED)
    counts = {name: spec[0] for name, spec in POPULATIONS.items()}
    dev_counts = {name: 3 * count // 5 for name, count in counts.items()}
    remainder = 3 * sum(counts.values()) // 5 - sum(dev_counts.values())
    for name in sorted(counts, key=lambda name: 3 * counts[name] % 5, reverse=True)[:remainder]:
        dev_counts[name] += 1

    rows = []
    for name, (count, is_scan, components) in POPULATIONS.items():
        membership = rng.choice(len(components), count, p=[item[0] for item in components])
        flows = np.empty((count, len(FEATURES)))
        for i, (_, means, deviations) in enumerate(components):
            selected = membership == i
            for j, (feature, mean, sd) in enumerate(zip(FEATURES, means, deviations, strict=True)):
                flows[selected, j] = truncated_normal(rng, int(selected.sum()), mean, sd, DOMAINS[feature])
        development = np.zeros(count, dtype=bool)
        development[split_rng.permutation(count)[:dev_counts[name]]] = True
        for values, in_dev in zip(flows, development, strict=True):
            rows.append((*[f"{value:.6f}" for value in values], name, is_scan, "dev" if in_dev else "test"))

    for i, row in enumerate(rng.permutation(len(rows)), 1):
        yield (f"S{i:04d}", *rows[row])


def write_dataset(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(generate_rows())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PATH)
    output = parser.parse_args().output
    write_dataset(output)
    print(f"{sum(spec[0] for spec in POPULATIONS.values())} synthetic flows written to {output}")
