"""Search the finite capacity and navigation grid with confidence constraints."""

from itertools import product
from math import sqrt

import numpy as np
from scipy.stats import t

from lab10.common import (
    FINAL_STOP, INDEPENDENT_FIRST, LIMITS, NAVIGATION_BUDGET, Candidate, assess, estimate,
    evaluate, flat_runs, parser, planned_seeds, warmup_from, write_csv, write_json,
)


CANDIDATES = tuple(Candidate(a, b, rule) for a, b, rule in product(range(2, 5), range(2, 5), "ABC"))


def comparison(runs, alternate):
    left = np.array([r["p95"] for r in runs["B-4-4"]])
    right = np.array([r["p95"] for r in runs["C-4-4"]])
    independent = np.array([r["p95"] for r in alternate])
    paired = estimate(right - left)
    var_a = left.var(ddof=1) / len(left)
    var_b = independent.var(ddof=1) / len(independent)
    df = (var_a + var_b) ** 2 / (var_a ** 2 / (len(left) - 1) + var_b ** 2 / (len(independent) - 1))
    half = float(t.ppf(.975, df)) * sqrt(var_a + var_b)
    return {"paired": paired, "independent": {"mean": float(independent.mean() - left.mean()),
                                             "half": half, "df": float(df)},
            "half_reduction_pct": 100 * (1 - paired["half"] / half),
            "paired_correlation": float(np.corrcoef(left, right)[0, 1])}


def order(row):
    return row["total_gates"], row["cost_azn"], row["metrics"]["p95"]["mean"], row["config"]


def run(outdir, jobs):
    warmup = warmup_from(outdir)
    seeds = planned_seeds(outdir)
    runs = evaluate(CANDIDATES, seeds, warmup, jobs)
    results = [assess(config, runs[config.name]) for config in CANDIDATES]
    feasible = sorted((r for r in results if r["admissible"]), key=order)
    robust = sorted((r for r in feasible if r["robust"]), key=order)
    print(f"Search: {len(feasible)} admissible, {len(robust)} with one-halfwidth reserve", flush=True)

    other = Candidate(4, 4, "C")
    independent = evaluate((other,), range(INDEPENDENT_FIRST, INDEPENDENT_FIRST + len(seeds)), warmup, jobs)[other.name]
    crn = comparison(runs, independent)
    summary = {"seeds": list(seeds), "stop_min": FINAL_STOP, "limits": LIMITS,
               "nav_budget_azn": NAVIGATION_BUDGET, "configurations": results,
               "admissible_order": [r["config"] for r in feasible], "robust_order": [r["config"] for r in robust],
               "crn": crn}
    write_csv(outdir / "search_runs.csv.gz", flat_runs(runs))
    write_csv(outdir / "independent_c44.csv", independent)
    write_json(outdir / "search.json", summary)
    return summary, runs


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    run(args.outdir, args.jobs)
