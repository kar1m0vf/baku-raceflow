"""Compare three route rules and four gate counts with common input draws."""

import argparse
import csv
import json
from math import sqrt
from statistics import mean, stdev

from scipy.stats import t

from des_model import ROOT, load_inputs, make_plans, settings_for, simulate, summarise


OUTPUT = ROOT / "experiments/lw6"
CAPACITIES = (1, 2, 3, 4)
STRATEGIES = ("A", "B", "C")
FIRST_SEED = 4101
TARGETS = {"viewer_p90_min": 20.0, "viewer_coverage_pct": 98.0, "ordinary_p90_min": 8.0}


def interval(values):
    samples = [v for v in values if v is not None]
    n = len(samples)
    if n < 2:
        return {"n": n, "mean": mean(samples) if n else None, "half": None}
    half = float(t.ppf(0.975, n - 1)) * stdev(samples) / sqrt(n)
    return {"n": n, "mean": mean(samples), "half": half}


def format_interval(i):
    if i["half"] is None:
        return "—"
    return f'{i["mean"]:.2f} ± {i["half"]:.2f}'


def key_results(metrics):
    coverage = metrics["spectator_coverage_45"]
    ordinary_coverage = metrics["ordinary"]["coverage_30"]
    return {
        "viewer_p90_min": metrics["spectator_p90_min"],
        "viewer_coverage_pct": coverage * 100 if coverage is not None else None,
        "ordinary_p90_min": metrics["ordinary"]["p90_wait_min"],
        "ordinary_coverage_pct": ordinary_coverage * 100 if ordinary_coverage is not None else None,
        "queue_max_sahil": metrics["stations"]["Sahil"]["queue_max"],
        "queue_max_icheri": metrics["stations"]["Icherisheher"]["queue_max"],
        "util_sahil": metrics["stations"]["Sahil"]["utilisation"],
        "util_icheri": metrics["stations"]["Icherisheher"]["utilisation"],
    }


def run_seed(inputs, seed, profile, capacities, strategies, *, empirical_service=False):
    template = settings_for(inputs)
    plans = make_plans(template, inputs, seed, empirical_service=empirical_service)
    records = []
    for n in capacities:
        for strategy in strategies:
            settings = settings_for(inputs, strategy=strategy, capacity=(n, n))
            metrics = summarise(simulate(settings, plans))
            records.append({
                "profile": profile, "gates_per_station": n, "strategy": strategy, "seed": seed,
                **key_results(metrics),
            })
    return records


def summary_block(rows, gates, strategy, profile):
    samples = [r for r in rows if (r["gates_per_station"], r["strategy"], r["profile"])
               == (gates, strategy, profile)]
    return {
        "profile": profile,
        "gates_per_station": gates,
        "strategy": strategy,
        **{name: interval(row[name] for row in samples) for name in TARGETS},
    }


def paired_differences(rows, gates, profile):
    pairs = {
        route: {row["seed"]: row for row in rows
                if (row["gates_per_station"], row["strategy"], row["profile"])
                == (gates, route, profile)}
        for route in ("A", "C")
    }
    if set(pairs["A"]) != set(pairs["C"]):
        raise RuntimeError("strategies must be compared on identical seeds")
    differences = {}
    for metric in TARGETS:
        a_and_c = [(a[metric], pairs["C"][seed][metric]) for seed, a in pairs["A"].items()]
        differences[metric] = interval(c - a for a, c in a_and_c if a is not None and c is not None)
    return {"profile": profile, "gates_per_station": gates, **differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=40)
    parser.add_argument("--outdir", type=type(OUTPUT), default=OUTPUT)
    args = parser.parse_args()
    if args.replications < 2:
        parser.error("two or more runs are needed for a confidence interval")

    inputs = load_inputs()
    busy = {**inputs, "background": inputs["busy_background"]}
    seeds = range(FIRST_SEED, FIRST_SEED + args.replications)
    rows = []
    for seed in seeds:
        rows.extend(run_seed(inputs, seed, "mean", CAPACITIES, STRATEGIES))
        rows.extend(run_seed(busy, seed, "busy_day", (3,), ("A", "C")))
        rows.extend(run_seed(inputs, seed, "empirical", (3,), ("A", "C"), empirical_service=True))

    comparisons = [summary_block(rows, n, rule, "mean") for n in CAPACITIES for rule in STRATEGIES]
    sensitivity = [summary_block(rows, 3, rule, profile)
                   for profile in ("busy_day", "empirical") for rule in ("A", "C")]
    pairs = [paired_differences(rows, n, "mean") for n in CAPACITIES]
    pairs.extend(paired_differences(rows, 3, profile) for profile in ("busy_day", "empirical"))
    print(f"Baku RaceFlow — {args.replications} paired seeds {seeds[0]}–{seeds[-1]}, "
          f"{len(rows)} simulations, 95% Student intervals around per-run means")
    print(f'{"profile":12} {"gates/stn":>9} {"rule":>4} {"viewer p90, min":>19} '
          f'{"coverage, %":>18} {"ordinary p90, min":>20}')
    for row in comparisons + sensitivity:
        print(f'{row["profile"]:12} {row["gates_per_station"]:>9} {row["strategy"]:>4} '
              + " ".join(f"{format_interval(row[key]):>19}" for key in TARGETS))
    print(f"Busy-day rates come from {inputs['busy_day']}, another observed Boston input profile")
    print("Empirical uses draws with replacement from the 40 open card service durations")
    print("Paired C minus A (min, percentage points, min):")
    for row in pairs:
        print(f'  {row["profile"]:9} n={row["gates_per_station"]}  '
              + "   ".join(format_interval(row[key]) for key in TARGETS))
    print(f"Individual run {seeds[0]} at n=3 for C:")
    picked = next(r for r in rows if (r["seed"], r["gates_per_station"], r["strategy"], r["profile"])
                  == (seeds[0], 3, "C", "mean"))
    print("  " + ", ".join(f"{k}={picked[k]:.4f}" if picked[k] is not None else f"{k}=—" for k in TARGETS))

    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "sweep_runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.outdir / "sweep_summary.json").write_text(json.dumps(
        {
            "replications": args.replications, "seeds": list(seeds),
            "configurations": comparisons, "sensitivity": sensitivity,
            "paired_C_minus_A": pairs, "single_run": picked, "busy_day": inputs["busy_day"],
        },
        ensure_ascii=False, indent=2, allow_nan=False,
    ) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
