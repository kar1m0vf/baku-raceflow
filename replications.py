"""Select the fixed replication count and compare equal simulation-time budgets."""

from math import ceil, sqrt

from scipy.stats import norm, t

from lab10.common import (
    BUDGET_FIRST, FINAL_FIRST, PILOT_FIRST, Candidate, estimate, evaluate, flat_runs,
    parser, warmup_from, write_csv, write_json,
)


PILOT_N = 20
PILOT = (Candidate(3, 3, "A"), Candidate(3, 3, "B"), Candidate(4, 4, "B"), Candidate(4, 4, "C"))
BUDGET_OPTIONS = ((48, 90), (36, 120), (24, 180))


def required_n(pilot, fraction):
    target = pilot["mean"] * fraction
    if target <= 0:
        raise ValueError("Relative precision needs a positive pilot mean")
    sd = pilot["sd"]
    n = max(2, ceil((norm.ppf(.975) * sd / target) ** 2))
    while t.ppf(.975, n - 1) * sd / sqrt(n) > target:
        n += 1
    return n


def run(outdir, jobs):
    warmup = warmup_from(outdir)
    pilot_seeds = tuple(range(PILOT_FIRST, PILOT_FIRST + PILOT_N))
    pilot = evaluate(PILOT, pilot_seeds, warmup, jobs)
    planning = []
    for config, runs in pilot.items():
        preview = estimate(row["p95"] for row in runs)
        planning.append({"config": config, **preview, "n_10pct": required_n(preview, .10),
                         "n_5pct": required_n(preview, .05)})
    planned_n = max(PILOT_N, *(row["n_5pct"] for row in planning))
    print(f"Pilot: {planned_n} independent final replications per cell for target 5%", flush=True)

    reference = Candidate(4, 4, "B")
    final_seeds = tuple(range(FINAL_FIRST, FINAL_FIRST + planned_n))
    fixed = evaluate((reference,), final_seeds, warmup, jobs)[reference.name]
    choices = sorted({n for n in (5, 10, 20, 40, 60, planned_n) if n <= planned_n})
    prefixes = [{**estimate(row["p95"] for row in fixed[:n])} for n in choices]

    comparison = []
    budget_runs = []
    for n, length in BUDGET_OPTIONS:
        candidate = Candidate(2, 2, "A")
        seeds = tuple(range(BUDGET_FIRST, BUDGET_FIRST + n))
        case = evaluate((candidate,), seeds, warmup, jobs, stop=length - warmup,
                        enforce_complete=False)[candidate.name]
        total_censored = sum(row["ordinary_incomplete"] for row in case)
        total_ordinary = sum(row["ordinary_n"] for row in case)
        comparison.append({"duration_min": length, "total_min": n * length, "stop_min": length - warmup,
                           "censored": total_censored, "total_ordinary": total_ordinary,
                           **estimate(row["p95"] for row in case)})
        budget_runs.extend({"duration_min": length, **row} for row in case)

    results = {"target_relative": .05, "pilot_seeds": list(pilot_seeds), "planned_n": planned_n,
               "pilot": planning, "prefix_config": reference.name, "prefixes": prefixes, "budget": comparison}
    write_json(outdir / "precision.json", results)
    write_csv(outdir / "pilot_runs.csv", flat_runs(pilot))
    write_csv(outdir / "budget_runs.csv", budget_runs)
    print(f"Fixed series at {reference.name}: {prefixes[-1]['mean']:.3f} ± {prefixes[-1]['half']:.3f} min", flush=True)
    return results


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    run(args.outdir, args.jobs)
