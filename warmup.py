"""Estimate the pre-finish background warmup with centered Welch smoothing."""

from hashlib import sha256

import numpy as np

from des_model import load_inputs, make_plans, settings_for, simulate
from lab10.common import PROTOCOL, batches, parser, write_csv, write_json


BIN_COUNT = 60
HALFWIDTHS = (2, 4, 8)
REPS = 32
FIRST_SEED = 7101
PLATEAU_BINS = 20
CONSECUTIVE = 4


def background_replication(task):
    inputs, seed = task
    settings = settings_for(inputs, capacity=(2, 2), warmup_min=0, window_min=BIN_COUNT, stop_min=BIN_COUNT + 5)
    result = simulate(settings, make_plans(settings, inputs, seed))
    minutes, waits_seconds = [], []
    for p in result.passengers:
        if p.station != 0:
            continue
        if p.admit_min is None:
            raise RuntimeError("Welch must observe each included wait")
        minutes.append(int(p.plan.start_min))
        waits_seconds.append(60 * (p.admit_min - p.queue_min))
    counts = np.bincount(minutes, minlength=BIN_COUNT)
    totals = np.bincount(minutes, weights=waits_seconds, minlength=BIN_COUNT)
    return np.divide(totals, counts, out=np.full(BIN_COUNT, np.nan), where=counts > 0)


def centered(values, w):
    out = np.full(len(values), np.nan)
    out[w:-w] = np.lib.stride_tricks.sliding_window_view(values, 2 * w + 1).mean(axis=1)
    return out


def plateau_boundary(curve, reference, tolerance):
    within = np.abs(curve - reference) <= tolerance
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(within, CONSECUTIVE).all(axis=1))
    return int(hits[0]) + CONSECUTIVE if len(hits) else None


def run(outdir, jobs):
    original = load_inputs()
    rates = original["background"][0]["rate_per_min"]
    inputs = {**original, "spectator_count": 0,
              "background": [{"start_min": 0, "end_min": BIN_COUNT, "rate_per_min": rates}]}
    seeds = list(range(FIRST_SEED, FIRST_SEED + REPS))
    series = batches(background_replication, ((inputs, seed) for seed in seeds), jobs)
    raw = np.nanmean(series, axis=0)
    if not np.isfinite(raw).all():
        raise RuntimeError("Every time bin needs an observed mean")
    smooth = {w: centered(raw, w) for w in HALFWIDTHS}
    reference = float(raw[-PLATEAU_BINS:].mean())
    tolerance = max(.15 * reference, .12)
    boundaries = {str(w): plateau_boundary(values, reference, tolerance) for w, values in smooth.items()}
    chosen = boundaries["4"]
    if chosen is None or chosen > 30:
        raise RuntimeError("The registered test did not establish a plateau within the 30-minute input history")
    write_csv(outdir / "welch.csv", [
        {"minute": minute + .5, "mean_sec": float(raw[minute]),
         **{f"w{w}_sec": float(values[minute]) if np.isfinite(values[minute]) else "" for w, values in smooth.items()}}
        for minute in range(BIN_COUNT)
    ])
    write_csv(outdir / "welch_runs.csv.gz", [
        {"seed": seed, "minute": minute + .5, "mean_sec": float(value) if np.isfinite(value) else ""}
        for seed, row in zip(seeds, series, strict=True) for minute, value in enumerate(row)
    ])
    result = {"protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(), "seeds": seeds, "bin_min": 1,
              "rate_per_min": rates, "plateau_sec": reference, "tolerance_sec": tolerance,
              "boundaries_min": boundaries, "selected_min": chosen}
    write_json(outdir / "warmup.json", result)
    print(f"Welch: plateau {reference:.4f} s ± {tolerance:.4f} s, boundaries {boundaries}, warmup {chosen} min", flush=True)
    return result


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    run(args.outdir, args.jobs)
