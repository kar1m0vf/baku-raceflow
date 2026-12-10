"""Replay the published DES and ABM experiments and re-evaluate the Lab 8 ranking."""

import csv
from math import isclose
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import abm_model
from abm_experiments import measures
from decision import ABM_RUNS, DES_RUNS
from des_model import ROOT, load_inputs, make_plans, settings_for, simulate, summarise
from lab10.common import batches, clip_plans, estimate, parser, read_json, warmup_from, write_csv, write_json
from sweep import CAPACITIES, FIRST_SEED, STRATEGIES, TARGETS, key_results


AGENT_LEVELS = (.6, .8, 1, 1.2, 1.4, 1.6)
AGENT_METRICS = ("viewer_p90", "ordinary_p90", "coverage_pct", "jump_pp")
HISTORIC_N = 40


def historical_plans(inputs, seed, warmup, empirical=False):
    original = settings_for(inputs)
    plans = make_plans(original, inputs, seed, empirical_service=empirical)
    return clip_plans(plans, warmup, original.stop_min)


def replay_des_seed(task):
    inputs, seed, warmup = task
    cases = (("mean", inputs, CAPACITIES, STRATEGIES, False),
             ("busy_day", {**inputs, "background": inputs["busy_background"]}, (3,), ("A", "C"), False),
             ("empirical", inputs, (3,), ("A", "C"), True))
    records = []
    for profile, scenario, gate_counts, strategies, empirical in cases:
        plans = historical_plans(scenario, seed, warmup, empirical)
        for count in gate_counts:
            for strategy in strategies:
                cfg = settings_for(scenario, warmup_min=warmup, capacity=(count, count), strategy=strategy)
                metrics = key_results(summarise(simulate(cfg, plans)))
                records.append({"profile": profile, "gates_per_station": count, "strategy": strategy,
                                "seed": seed, **metrics})
    return records


def replay_agent_seed(task):
    inputs, seed, warmup = task
    cfg = settings_for(inputs, warmup_min=warmup, strategy="C", capacity=(3, 3))
    plans = historical_plans(inputs, seed, warmup)
    return {"des": measures(simulate(cfg, plans)), **{
        f"alpha={alpha}": measures(abm_model.run(cfg, plans, refresh_min=3, sensitivity=alpha))
        for alpha in AGENT_LEVELS
    }}


def replay_agent_prompt(task):
    inputs, seed, warmup, alpha = task
    cfg = settings_for(inputs, warmup_min=warmup, strategy="C", capacity=(3, 3))
    plans = historical_plans(inputs, seed, warmup)
    return measures(abm_model.run(cfg, plans, refresh_min=.5, sensitivity=alpha))


def des_index(rows):
    return {(r["profile"], int(r["gates_per_station"]), r["strategy"], int(r["seed"])): r for r in rows}


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compare_des(old, new):
    assert old.keys() == new.keys()
    groups = sorted({key[:3] for key in new})
    comparisons = []
    for profile, n, strategy in groups:
        keys = [key for key in new if key[:3] == (profile, n, strategy)]
        compare = {}
        for metric in TARGETS:
            before = np.array([float(old[key][metric]) for key in keys])
            after = np.array([float(new[key][metric]) for key in keys])
            compare[metric] = {"before": estimate(before), "after": estimate(after),
                               "delta": estimate(after - before),
                               "changed": int(np.count_nonzero(np.abs(after - before) > 1e-9))}
        comparisons.append({"profile": profile, "gates": n, "rule": strategy, "metrics": compare})
    return comparisons


def compare_agents(before, after, target, alpha):
    summary = {}
    for case in dict.fromkeys(row["config"] for row in after):
        new_group = [r for r in after if r["config"] == case]
        old_group = [r for r in before if r["config"] == case]
        if [int(r["seed"]) for r in old_group] != [r["seed"] for r in new_group]:
            raise RuntimeError("Historical agent seeds do not match")
        summary[case] = {metric: {"before": estimate(float(r[metric]) for r in old_group),
                                  "after": estimate(r[metric] for r in new_group)} for metric in AGENT_METRICS}
    selected = f"alpha={alpha}"
    prompt_diff = {metric: estimate(a[metric] - b[metric] for a, b in zip(
        (r for r in after if r["config"] == "refresh=.5"),
        (r for r in after if r["config"] == selected), strict=True)) for metric in AGENT_METRICS}
    return {"target": float(target), "alpha": alpha, "cases": summary, "fresh_minus_delayed": prompt_diff}


def rerank(outdir, des_rows, agent_rows):
    with TemporaryDirectory(prefix="raceflow-lw10-") as directory:
        scratch = Path(directory)
        des, abm = scratch / "sweep_runs.csv", scratch / "abm_runs.csv"
        write_csv(des, des_rows)
        write_csv(abm, agent_rows)
        subprocess.run([sys.executable, str(ROOT / "decision.py"), "--des-runs", str(des), "--abm-runs", str(abm),
                        "--outdir", str(scratch)], check=True, capture_output=True, text=True)
        result = read_json(scratch / "decision.json")
    write_json(outdir / "lw8_recalculated.json", result)
    old = read_json(ROOT / "experiments/lw8/decision.json")
    return {"old_orders": old["orders"], "orders": result["orders"], "ids": result["ids"],
            "n_common": len(result["common_seeds"]), "old_matrix": old["decision_matrix"],
            "matrix": result["decision_matrix"]}


def run(outdir, jobs):
    warmup = warmup_from(outdir)
    inputs = load_inputs()
    historical = des_index(load_csv(DES_RUNS))
    control = des_index(replay_des_seed((inputs, FIRST_SEED, 30)))
    for key, row in control.items():
        for metric in TARGETS:
            assert isclose(row[metric], float(historical[key][metric]), rel_tol=0, abs_tol=1e-9)
    seeds = range(FIRST_SEED, FIRST_SEED + HISTORIC_N)
    des_rows = [row for block in batches(replay_des_seed, ((inputs, seed, warmup) for seed in seeds), jobs)
                for row in block]
    comparisons = compare_des(historical, des_index(des_rows))
    print(f"Replay: {len(des_rows)} DES replications complete", flush=True)

    agent_seeds = range(FIRST_SEED, FIRST_SEED + 20)
    grid = batches(replay_agent_seed, ((inputs, seed, warmup) for seed in agent_seeds), jobs)
    target = np.mean([r["des"][0] for r in grid])
    alpha = min(AGENT_LEVELS, key=lambda a: abs(np.mean([r[f"alpha={a}"][0] for r in grid]) - target))
    prompt = batches(replay_agent_prompt, ((inputs, seed, warmup, alpha) for seed in agent_seeds), jobs)
    agent_rows = [
        {"config": key, "seed": seed, **dict(zip(AGENT_METRICS, values, strict=True))}
        for seed, row, fresh in zip(agent_seeds, grid, prompt, strict=True)
        for key, values in {**row, "refresh=.5": fresh}.items()
    ]
    agents = compare_agents(load_csv(ABM_RUNS), agent_rows, target, alpha)
    ranking = rerank(outdir, des_rows, agent_rows)
    results = {"old_warmup": 30, "warmup": warmup, "des_replicates": len(des_rows), "des": comparisons,
               "agent_replicates": len(agent_rows), "agent": agents, "ranking": ranking}
    write_csv(outdir / "lw6_replay.csv.gz", des_rows)
    write_csv(outdir / "lw7_replay.csv.gz", agent_rows)
    write_json(outdir / "replay.json", results)
    print(f"Replay: new alpha={alpha}; AHP leader {ranking['orders']['ahp']['order'][0]}, "
          f"TOPSIS leader {ranking['orders']['topsis']['order'][0]}", flush=True)
    return results


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    run(args.outdir, args.jobs)
