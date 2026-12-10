"""Confirm the recommendation and vary four inputs one at a time."""

from des_model import load_inputs
from lab10.common import (
    SENSITIVITY_FIRST, Candidate, assess, evaluate, flat_runs, parser, read_json,
    warmup_from, write_csv, write_json,
)


def scenarios(inputs):
    yield "base", inputs, False
    for percent in (-10, 10):
        factor = 1 + percent / 100
        background = [{**r, "rate_per_min": [rate * factor for rate in r["rate_per_min"]]}
                      for r in inputs["background"]]
        yield f"background_{percent:+d}", {**inputs, "background": background}, False
        n = round(inputs["spectator_count"] * factor)
        yield f"viewers_{percent:+d}", {**inputs, "spectator_count": n}, False
    for percent in (-20, 20):
        follow = [min(1, p * (1 + percent / 100)) for p in inputs["follow_share"]]
        yield f"follow_{percent:+d}", {**inputs, "follow_share": follow}, False
    yield "empirical", inputs, True


def run(outdir, jobs):
    warmup = warmup_from(outdir)
    search = read_json(outdir / "search.json")
    seeds = tuple(range(SENSITIVITY_FIRST, SENSITIVITY_FIRST + len(search["seeds"])))
    ids = search["robust_order"][:2]
    wanted = {row["config"]: Candidate(row["sahil"], row["icheri"], row["rule"])
              for row in search["configurations"]}
    candidates = tuple(wanted[name] for name in ids)
    inputs = load_inputs()
    cases, all_runs = {}, []
    if not candidates:
        print("Sensitivity: no robust nominal candidate", flush=True)
    for label, scenario, empirical in scenarios(inputs) if candidates else ():
        runs = evaluate(candidates, seeds, warmup, jobs, inputs=scenario, empirical=empirical)
        cases[label] = {c.name: assess(c, runs[c.name]) for c in candidates}
        all_runs.extend({"scenario": label, **r} for r in flat_runs(runs))
    summary = {"seeds": list(seeds), "configs": ids, "cases": cases}
    write_json(outdir / "sensitivity.json", summary)
    if all_runs:
        write_csv(outdir / "sensitivity_runs.csv.gz", all_runs)
    print(f"Sensitivity: {len(cases)} scenarios for {', '.join(ids)}", flush=True)
    return summary


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    run(args.outdir, args.jobs)
