"""Fit background intensities and positive faregate service times for Lab 6."""

from collections import defaultdict
import csv
import json

import numpy as np
from scipy import stats

from clean import CLEAN, ROOT


OUTPUT = ROOT / "experiments/lw6/calibration.json"
STATION_ORDER = ("Copley", "Arlington")
BOOTSTRAPS = 1999


def pearson(counts):
    estimate = counts.mean(axis=-2, keepdims=True)
    denominator = np.where(estimate > 0, estimate, 1)
    return np.sum((counts - estimate) ** 2 / denominator, axis=(-2, -1))


def fit_background():
    with (CLEAN / "background_30min.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    dates = sorted({row["date"] for row in rows})
    offsets = sorted({int(row["start_min"]) for row in rows})
    lookup = {(row["date"], row["source_station"], int(row["start_min"])): int(row["entries"]) for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate interval in the clean table")
    table = np.array([[[lookup[day, station, offset] for offset in offsets] for day in dates]
                      for station in STATION_ORDER])
    mean_counts = table.mean(axis=1)
    rng = np.random.default_rng(6091)
    diagnostics = {}
    for station, samples, expected in zip(STATION_ORDER, table, mean_counts, strict=True):
        measured = float(pearson(samples))
        trials = rng.poisson(expected, size=(BOOTSTRAPS, *samples.shape))
        p_value = (1 + np.count_nonzero(pearson(trials) >= measured)) / (BOOTSTRAPS + 1)
        df = (len(dates) - 1) * len(offsets)
        diagnostics[station] = dict(n_days=len(dates), dispersion=measured/df, p_value=p_value)
        print(f"{station:10} Pearson={measured:.3f}, df={df}, dispersion={measured/df:.3f}, "
              f"p_boot={p_value:.4f}, {'REJECT' if p_value < 0.05 else 'do not reject'} count model")

    busy_index = int(np.argmax(table.sum(axis=(0, 2))))

    def rates(counts):
        return [
            {"start_min": start, "end_min": start + 15,
             "rate_per_min": [float(x) / 30 for x in column]}
            for offset, column in zip(offsets, counts.T, strict=True)
            for start in (offset, offset + 15)
        ]

    for i, start in enumerate(offsets):
        a, b = mean_counts[:, i] / 30
        print(f"  [{start:>3},{start + 30:>3}) min  Copley={a:6.3f}/min  Arlington={b:6.3f}/min")
    return rates(mean_counts), rates(table[:, busy_index, :]), dates[busy_index], diagnostics


def fit_gate():
    groups = defaultdict(list)
    with (CLEAN / "gate_seconds.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["payment"]].append(float(row["seconds"]))
    diagnosis = {}
    for name, seed in (("card", 6031), ("code", 6032)):
        data = np.asarray(groups[name])
        shape, _, scale_sec = stats.gamma.fit(data, floc=0)
        gof = stats.goodness_of_fit(
            stats.gamma, data, known_params={"loc": 0}, statistic="ad",
            n_mc_samples=BOOTSTRAPS, rng=np.random.default_rng(seed),
        )
        diagnosis[name] = {
            "n": len(data),
            "mean_seconds": float(data.mean()),
            "sd_seconds": float(data.std(ddof=1)),
            "min_seconds": float(data.min()),
            "max_seconds": float(data.max()),
            "shape": float(shape),
            "scale_sec": float(scale_sec),
            "ad": float(gof.statistic),
            "p_value": float(gof.pvalue),
        }
        print(f"{name:4} n={len(data)}, mean={data.mean():.3f} s, sd={data.std(ddof=1):.3f} s, "
              f"gamma(shape={shape:.4f}, scale={scale_sec:.5f} s), AD={gof.statistic:.4f}, "
              f"p_boot={gof.pvalue:.4f}, {'REJECT' if gof.pvalue < 0.05 else 'do not reject'}")
    transfer = diagnosis["card"]
    return {"shape": transfer["shape"], "scale_min": transfer["scale_sec"]/60}, diagnosis, groups["card"]


def main():
    print("Baku RaceFlow — public-source proxy calibration")
    print("Background: conditional Poisson counts per 30 min; no event-level gaps available")
    background, busy_background, busy_day, bg_gof = fit_background()
    print("\nService: positive gamma, location fixed at zero; AD bootstraps re-fit parameters")
    gate, gate_gof, gate_card_seconds = fit_gate()
    print(f"Transfer: MBTA Copley -> Sahil; Arlington -> Icherisheher; busiest complete day {busy_day}")
    print("Service transfer: Wang Table S1 card sample -> both stations; QR fit is diagnostic")
    # The daily Baku increase across both stations in Lab 1 was 14,891
    # validations. One fifth rounded to the nearest 100 is a study scenario.
    data = {
        "source_note": "Boston and Beijing proxies; Baku spectator demand and walking are scenarios",
        "background": background,
        "busy_background": busy_background,
        "busy_day": busy_day,
        "background_gof": bg_gof,
        "gate_gamma": gate,
        "gate_gof": gate_gof,
        "gate_card_seconds": gate_card_seconds,
        "spectator_count": 3000,
        "spectator_weights": [0.55, 0.25, 0.15, 0.05],
        "reduced_speed_share": 0.20,
        "follow_share": [0.80, 0.70],
        "walk_means_min": [[5.5, 13.0], [7.0, 16.5]],
        "walk_shape": 25.0,
        "patience_min": None,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
