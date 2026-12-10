"""Run the existing FIFO model on paired passenger plans for Lab 10."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import gzip
import io
import json
from math import ceil, sqrt
import os
from pathlib import Path

import numpy as np
from scipy.stats import t

from des_model import ROOT, load_inputs, make_plans, settings_for, simulate, summarise


OUTPUT = ROOT / "experiments" / "lw10"
PROTOCOL = ROOT / "reports" / "lw10_protocol.md"
FINAL_STOP = 360
PILOT_FIRST = 8101
BUDGET_FIRST = 9101
FINAL_FIRST = 100001
INDEPENDENT_FIRST = 200001
SENSITIVITY_FIRST = 300001
NAVIGATION_COST = {"A": 0, "B": 120, "C": 340}
NAVIGATION_BUDGET = 500
LIMITS = {"p95": (8, "upper"), "viewer_p90": (20, "upper"), "coverage_pct": (98, "lower")}


@dataclass(frozen=True)
class Candidate:
    sahil: int
    icheri: int
    rule: str

    @property
    def name(self):
        return f"{self.rule}-{self.sahil}-{self.icheri}"

    @property
    def key(self):
        return self.sahil + self.icheri, NAVIGATION_COST[self.rule]


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--outdir", type=Path, default=OUTPUT)
    cli.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    return cli


def batches(worker, tasks, jobs):
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    if jobs == 1:
        return list(map(worker, tasks))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(worker, tasks))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run the preceding phase or run_lw10.py.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")
    if path.suffix == ".gz":
        with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write(data)
    else:
        path.write_bytes(data)


def estimate(values):
    values = np.array(tuple(values), dtype=float)
    n = len(values)
    if n < 2 or not np.isfinite(values).all():
        raise ValueError("Intervals require two or more finite replications")
    m, sd = float(values.mean()), float(values.std(ddof=1))
    h = float(t.ppf(.975, n - 1)) * sd / sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "half": h, "lower": m - h, "upper": m + h}


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def clip_plans(plans, warmup, stop):
    # Keep the identical post-finish passengers, their times and service draws.
    return tuple(plan for plan in plans if -warmup <= plan.start_min <= stop)


def ordinary_waits(result):
    """One wait per ordinary cohort member, lower-bounded at administrative stop."""
    s = result.settings
    values = []
    incomplete = 0
    for p in result.passengers:
        if p.plan.spectator or not 0 <= p.plan.start_min < s.window_min:
            continue
        if p.queue_min is None or p.leave_min is not None:
            raise RuntimeError("The cohort presumes immediate entry and no abandonments")
        end = s.stop_min if p.admit_min is None else p.admit_min
        incomplete += p.admit_min is None
        values.append(end - p.queue_min)
    return values, incomplete


def _evaluate_seed(task):
    inputs, seed, candidates, warmup, stop, empirical, enforce_complete = task
    template = settings_for(inputs)
    plans = clip_plans(make_plans(template, inputs, seed, empirical_service=empirical), warmup, stop)
    records = []
    for candidate in candidates:
        settings = settings_for(inputs, strategy=candidate.rule, capacity=(candidate.sahil, candidate.icheri),
                                stop_min=stop, warmup_min=warmup)
        result = simulate(settings, plans)
        waits, incomplete = ordinary_waits(result)
        if enforce_complete and incomplete:
            raise RuntimeError(f"{candidate.name}, seed {seed}: {incomplete} cohort waits censored")
        summary = summarise(result)
        records.append({
            "config": candidate.name, "seed": seed, "p95": p95(waits),
            "viewer_p90": summary["spectator_p90_min"], "coverage_pct": 100 * summary["spectator_coverage_45"],
            "ordinary_n": len(waits), "ordinary_incomplete": incomplete,
        })
    return records


def evaluate(candidates, seeds, warmup, jobs, *, inputs=None, empirical=False,
             stop=FINAL_STOP, enforce_complete=True):
    inputs = load_inputs() if inputs is None else inputs
    tasks = ((inputs, seed, candidates, warmup, stop, empirical, enforce_complete) for seed in seeds)
    runs = {candidate.name: [] for candidate in candidates}
    for records in batches(_evaluate_seed, tasks, jobs):
        for row in records:
            runs[row["config"]].append(row)
    return runs


def flat_runs(runs):
    return [row for rows in runs.values() for row in rows]


def estimates(rows):
    return {metric: estimate(row[metric] for row in rows) for metric in LIMITS}


def assess(candidate, rows):
    results = estimates(rows)
    margins = {
        metric: (limit - results[metric][bound] if bound == "upper" else results[metric][bound] - limit)
        for metric, (limit, bound) in LIMITS.items()
    }
    passed = all(value >= 0 for value in margins.values()) and candidate.key[1] <= NAVIGATION_BUDGET
    return {
        "config": candidate.name, "sahil": candidate.sahil, "icheri": candidate.icheri, "rule": candidate.rule,
        "total_gates": candidate.key[0], "cost_azn": candidate.key[1], "metrics": results,
        "margins": margins, "admissible": passed,
        "robust": passed and all(margin >= results[metric]["half"] for metric, margin in margins.items()),
    }


def warmup_from(outdir):
    return read_json(outdir / "warmup.json")["selected_min"]


def planned_seeds(outdir):
    n = read_json(outdir / "precision.json")["planned_n"]
    return tuple(range(FINAL_FIRST, FINAL_FIRST + n))
